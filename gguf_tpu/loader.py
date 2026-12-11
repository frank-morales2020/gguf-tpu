"""Load a GGUF file onto TPU (or GPU/CPU) as JAX arrays, for any supported arch.

* every tensor is dequantized with gguf-py (all llama.cpp quant types), in row
  chunks so host memory stays bounded, then re-encoded as bf16 / int8 / int4;
* layers are grouped into segments of identical structure; each segment's
  weights are written straight into stacked device buffers, one layer at a time.
"""
from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import gguf
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from gguf.quants import dequantize

from .meta import read_metadata
from .quant import encode_matmul, encode_rows
from .spec import ModelSpec, build_spec

_BLK = re.compile(r"^blk\.(\d+)\.(.+?)(?:\.(weight|bias|scale))?$")   # suffix optional (blk.N.ssm_a)
NOT_MATMUL = ("attn_sinks", "layer_output_scale", "rope_freqs", "ssm_conv1d", "ssm_a", "ssm_d")   # 1-D norms never match
NO_QUANT = ("ffn_gate_inp",)          # routers stay in high precision
ROW_TABLES = ("token_embd", "per_layer_token_embd")
CHUNK_ELEMS = 1 << 26
MIXED_INT4 = {"on": False}            # set per load: True for MoE models                 # ~256 MB of float32 per dequant chunk


def _key(name, suffix):
    return name if suffix in ("weight", None) else f"{name}.{suffix}"


def _np_shape(t):
    return tuple(reversed([int(d) for d in t.shape]))


def _dequant_rows(t, r0, r1):
    """Rows [r0, r1) of the leading dim of a GGUF tensor, as float32."""
    data = t.data[r0:r1]
    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                         gguf.GGMLQuantizationType.F64):
        return np.asarray(data, dtype=np.float32)
    return dequantize(np.asarray(data), t.tensor_type).astype(np.float32)


def _iter_chunks(t):
    """Yield (row_slice_start, float32 block) over the leading dim."""
    shape = _np_shape(t)
    lead = shape[0]
    per_row = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    step = max(1, CHUNK_ELEMS // max(per_row, 1))
    for r0 in range(0, lead, step):
        r1 = min(lead, r0 + step)
        yield r0, _dequant_rows(t, r0, r1).reshape((r1 - r0,) + shape[1:])


def _full(t):
    return np.concatenate([blk for _, blk in _iter_chunks(t)], axis=0) if _np_shape(t)[0] else \
        np.zeros(_np_shape(t), np.float32)


def encode_tensor(t, key, mode, act_dtype):
    """GGUF tensor -> stored numpy form. Matmul weights become [..., in, out]."""
    shape = _np_shape(t)
    base = key.split(".")[0]
    is_weight = not key.count(".")
    if base in ROW_TABLES:
        if mode in ("int8", "int4"):
            from .quant import ROW_GROUP
            g = ROW_GROUP if shape[1] % ROW_GROUP == 0 else shape[1]
            q = np.empty(shape, np.int8)
            s = np.empty((shape[0], shape[1] // g), np.float32)
            for r0, blk in _iter_chunks(t):
                e = encode_rows(blk, mode, act_dtype)
                q[r0:r0 + len(blk)], s[r0:r0 + len(blk)] = e["q"], e["s"]
            return {"q": q, "s": s}
        out = np.empty(shape, act_dtype)
        for r0, blk in _iter_chunks(t):
            out[r0:r0 + len(blk)] = blk.astype(act_dtype)
        return out
    matmul = is_weight and len(shape) >= 2 and base not in NOT_MATMUL   # exact: ssm_a != ssm_alpha
    if not matmul:
        return _full(t).astype(np.float32)
    quant = mode if (base not in NO_QUANT and int(np.prod(shape)) >= 65536) else \
        ("float32" if mode == "float32" else "bf16")
    if quant == "int4" and MIXED_INT4.get("on") and not base.endswith("_exps"):
        quant = "int8"      # MoE model: only the experts (most of the weights) go to 4 bits
    if len(shape) == 2:                       # (out, in) -> (in, out), chunked over out rows
        parts = [encode_matmul(np.ascontiguousarray(blk.T), quant, act_dtype)
                 for _, blk in _iter_chunks(t)]
        return _cat_last(parts)
    # experts (E, out, in) -> (E, in, out), one expert at a time
    parts = []
    for e in range(shape[0]):
        w = _dequant_rows(t, e, e + 1).reshape(shape[1:])
        parts.append(encode_matmul(np.ascontiguousarray(w.T)[None], quant, act_dtype))
    return _cat_first(parts)


def _cat_last(parts):
    if isinstance(parts[0], dict):
        out = {k: np.concatenate([p[k] for p in parts], axis=-1) for k in ("q", "s")}
        if parts[0].get("int4"):
            out["int4"] = True
        return out
    return np.concatenate(parts, axis=-1)


def _cat_first(parts):
    if isinstance(parts[0], dict):
        out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in ("q", "s")}
        if parts[0].get("int4"):
            out["int4"] = True
        return out
    return np.concatenate(parts, axis=0)


# --------------------------------------------------------------- placement
_SETTERS = {}


def _setter(sharding):
    if sharding not in _SETTERS:
        def f(buf, x, i):
            return jax.lax.dynamic_update_index_in_dim(buf, x.astype(buf.dtype), i, 0)
        _SETTERS[sharding] = jax.jit(f, donate_argnums=0,
                                     out_shardings=sharding if sharding is not None else None)
    return _SETTERS[sharding]


def _alloc(shape, dtype, sharding):
    f = jax.jit(lambda: jnp.zeros(shape, dtype),
                out_shardings=sharding if sharding is not None else None)
    return f()


def _put(x, int4, sharding=None):
    a = jax.device_put(x, sharding) if sharding is not None else jnp.asarray(x)
    return a.astype(jnp.int4) if int4 else a


class _Stacker:
    """Stacked [n, ...] device buffers filled one layer at a time (no host stacking)."""

    def __init__(self, n, shard_fn=None):
        self.n, self.bufs, self.shard_fn = n, {}, shard_fn

    def set(self, key, i, value):
        if isinstance(value, dict):
            int4 = bool(value.get("int4"))
            for sub in ("q", "s"):
                self._set1((key, sub), i, value[sub], int4 and sub == "q")
        else:
            self._set1((key,), i, value, False)

    def _set1(self, path, i, arr, int4):
        if path not in self.bufs:
            dtype = jnp.int4 if int4 else jnp.asarray(arr[:0] if arr.ndim else arr).dtype
            shard = self.shard_fn(path, (self.n,) + arr.shape) if self.shard_fn else None
            self.bufs[path] = (_alloc((self.n,) + arr.shape, dtype, shard), shard)
        buf, shard = self.bufs[path]
        self.bufs[path] = (_setter(shard)(buf, jnp.asarray(arr), i), shard)

    def tree(self):
        out = {}
        for path, (buf, _) in self.bufs.items():
            if len(path) == 1:
                out[path[0]] = buf
            else:
                out.setdefault(path[0], {})[path[1]] = buf
        return out


def compute_segments(spec: ModelSpec, layer_sigs):
    segs, a = [], 0
    for i in range(1, spec.n_layers + 1):
        if i == spec.n_layers or spec.layers[i] != spec.layers[a] or layer_sigs[i] != layer_sigs[a]:
            segs.append((a, i))
            a = i
    return tuple(segs)


def load_gguf(path: str, weight_dtype: str = "bf16", verbose: bool = True, shard_fn=None):
    """Returns (spec, segments, params) with params already on device."""
    if weight_dtype not in ("bf16", "int8", "int4", "float32"):
        raise ValueError("weight_dtype must be 'bf16', 'int8', 'int4' or 'float32'")
    act = np.float32 if weight_dtype == "float32" else ml_dtypes.bfloat16
    t0 = time.time()
    reader = gguf.GGUFReader(path)
    meta = read_metadata(reader)
    tensors = {t.name: t for t in reader.tensors}
    spec = build_spec(meta, set(tensors))
    MIXED_INT4["on"] = any(n.endswith("_exps.weight") for n in tensors)

    per_layer = [dict() for _ in range(spec.n_layers)]
    glob = {}
    for name, t in tensors.items():
        m = _BLK.match(name)
        if m and int(m.group(1)) < spec.n_layers:
            per_layer[int(m.group(1))][_key(m.group(2), m.group(3))] = t
        elif not m:
            base, _, suffix = name.rpartition(".")
            glob[_key(base, suffix)] = t
    sigs = [tuple(sorted((k, _np_shape(t)) for k, t in d.items())) for d in per_layer]
    segments = compute_segments(spec, sigs)

    # numpy dequant/encode releases the GIL: convert the next layer's tensors on
    # all CPU cores while the current layer is copied to the device.
    pool = ThreadPoolExecutor(max_workers=max(2, min(16, os.cpu_count() or 2)))

    def submit(li):
        return {key: pool.submit(encode_tensor, t, key, weight_dtype, act)
                for key, t in per_layer[li].items()}

    params = {"segments": []}
    pending = submit(0) if spec.n_layers else {}
    for si, (a, b) in enumerate(segments):
        st = _Stacker(b - a, (lambda path, shape, a=a: shard_fn("layer", path, shape, spec, a))
                      if shard_fn else None)
        for li in range(a, b):
            current = pending
            pending = submit(li + 1) if li + 1 < spec.n_layers else {}
            for key, fut in current.items():
                st.set(key, li - a, fut.result())
        params["segments"].append(st.tree())
        if verbose:
            print(f"  layers {a}-{b - 1} loaded ({time.time() - t0:.0f}s)", flush=True)
    pool.shutdown()

    for key, t in glob.items():
        if key in ("output_norm", "per_layer_proj_norm", "rope_freqs") or key.endswith(".bias"):
            params[key] = jnp.asarray(_full(t).astype(np.float32))
            continue
        v = encode_tensor(t, key, weight_dtype, act)
        sh = (lambda p, s: shard_fn("global", p, s, spec, 0)) if shard_fn else (lambda p, s: None)
        if isinstance(v, dict):
            int4 = bool(v.pop("int4", False))
            params[key] = {k: _put(x, int4 and k == "q", sh((key, k), x.shape)) for k, x in v.items()}
        else:
            params[key] = _put(v, False, sh((key,), v.shape))
    params.setdefault("rope_freqs", None)
    if "output" not in glob and weight_dtype in ("int8", "int4") and "token_embd" in glob:
        # Tied output head: keep a matmul-layout copy so each decode step is a plain
        # int8/int4 matmul instead of unpacking the whole embedding table.
        v = encode_tensor(glob["token_embd"], "output", weight_dtype, act)
        sh = (lambda p_, s_: shard_fn("global", p_, s_, spec, 0)) if shard_fn else (lambda p_, s_: None)
        if isinstance(v, dict):
            int4 = bool(v.pop("int4", False))
            params["output"] = {k: _put(x, int4 and k == "q", sh(("output", k), x.shape))
                                for k, x in v.items()}
        else:                                  # small vocab: stays bf16
            params["output"] = _put(v, False, sh(("output",), v.shape))

    if verbose:
        types = sorted({t.tensor_type.name for t in reader.tensors})
        print(f"Loaded {spec.arch} ({spec.n_layers} layers in {len(segments)} segment(s), "
              f"d={spec.n_embd}) from {types} -> {weight_dtype} in {time.time() - t0:.1f}s")
    return spec, segments, params

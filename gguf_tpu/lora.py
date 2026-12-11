"""LoRA adapters in llama.cpp's GGUF adapter format, applied at run time.

llama.cpp never merges an adapter: every matmul computes W x + scale * B (A x), with
scale = user_scale * alpha / rank (llama_adapter_lora_weight::get_scale). gguf_tpu does
the same, so the base weights stay loaded (and quantized) and adapters can be swapped.

Adapter tensors: "<base tensor>.lora_a" with numpy shape (rank, in) and
"<base tensor>.lora_b" with numpy shape (out, rank). token_embd is the exception:
lora_a (vocab, rank), lora_b (n_embd, rank) - see llama.cpp build_inp_embd.
"""
from __future__ import annotations

from collections import defaultdict

import gguf
import jax.numpy as jnp
import numpy as np

from .loader import _BLK, _full, _key
from .meta import read_metadata


def read_lora(path: str):
    reader = gguf.GGUFReader(path)
    meta = read_metadata(reader)
    if meta.get("general.type") != "adapter" or meta.get("adapter.type") != "lora":
        raise ValueError(f"{path} is not a llama.cpp LoRA adapter "
                         f"(general.type={meta.get('general.type')!r}, adapter.type={meta.get('adapter.type')!r})")
    alpha = float(meta.get("adapter.lora.alpha", 0.0) or 0.0)
    pairs = defaultdict(dict)
    for t in reader.tensors:
        name = t.name
        if name.endswith(".lora_a"):
            pairs[name[:-7]]["a"] = _full(t)
        elif name.endswith(".lora_b"):
            pairs[name[:-7]]["b"] = _full(t)
        elif name.endswith("_norm.weight"):
            continue                               # llama.cpp ignores norm vectors too
        else:
            raise ValueError(f"LoRA tensor '{name}' has unexpected suffix")
    for k, ab in pairs.items():
        if "a" not in ab or "b" not in ab:
            raise ValueError(f"LoRA tensor '{k}' is missing lora_a or lora_b")
    return alpha, dict(pairs), meta


def _scale(alpha, b, user_scale):
    rank = b.shape[1]                              # b->ne[0]
    return user_scale * alpha / rank if alpha else user_scale


def attach_lora(base_params, spec, segments, path: str, scale: float = 1.0, dtype=jnp.float32):
    """Return a params tree that applies the adapter at `path` on top of `base_params`
    (which is left untouched). Weight leaves become {"base", "lora_a", "lora_b"}."""
    alpha, pairs, meta = read_lora(path)
    arch = meta.get("general.architecture")
    if arch and arch != spec.arch:
        raise ValueError(f"adapter is for '{arch}', model is '{spec.arch}'")

    per_layer = defaultdict(dict)
    glob = {}
    for name, ab in pairs.items():
        m = _BLK.match(name)
        if m and m.group(3) in ("weight", None):
            per_layer[int(m.group(1))][_key(m.group(2), m.group(3))] = ab
        elif not m:
            glob[name[:-7] if name.endswith(".weight") else name] = ab
        else:
            raise ValueError(f"LoRA on '{name}' is not supported")

    params = dict(base_params)
    params["segments"] = []
    for (a, b), p_base in zip(segments, base_params["segments"]):
        p = dict(p_base)
        keys = sorted({k for li in range(a, b) for k in per_layer.get(li, {})})
        for key in keys:
            if key not in p_base:
                raise ValueError(f"adapter targets blk.*.{key}, which this model does not have")
            if isinstance(p_base[key], dict) and "q" not in p_base[key]:
                raise ValueError(f"LoRA on '{key}' (expert or special tensor) is not supported")
            found = [per_layer[li][key] for li in range(a, b) if key in per_layer.get(li, {})]
            n_in, n_out = found[0]["a"].shape[1], found[0]["b"].shape[0]
            r = max(ab["a"].shape[0] for ab in found)
            A = np.zeros((b - a, n_in, r), np.float32)       # zero rank padding is exact
            B = np.zeros((b - a, r, n_out), np.float32)
            for li in range(a, b):
                ab = per_layer.get(li, {}).get(key)
                if ab is None:
                    continue
                ra = ab["a"].shape[0]
                A[li - a, :, :ra] = ab["a"].T
                B[li - a, :ra, :] = (_scale(alpha, ab["b"], scale) * ab["b"]).T
            p[key] = {"base": p_base[key], "lora_a": jnp.asarray(A, dtype),
                      "lora_b": jnp.asarray(B, dtype)}
        params["segments"].append(p)

    for key, ab in glob.items():
        if key == "token_embd":
            params["token_embd_lora"] = {
                "a": jnp.asarray(ab["a"], dtype),                                    # (vocab, r)
                "b": jnp.asarray((_scale(alpha, ab["b"], scale) * ab["b"]).T, dtype)}  # (r, n_embd)
        elif key == "output" and "output" in base_params:
            params["output"] = {"base": base_params["output"],
                                "lora_a": jnp.asarray(ab["a"].T, dtype),
                                "lora_b": jnp.asarray((_scale(alpha, ab["b"], scale) * ab["b"]).T, dtype)}
        else:
            raise ValueError(f"LoRA on global tensor '{key}' is not supported")
    return params

"""TPU weight formats and matmuls.

A weight is either a plain array (bf16/f32) or a dict:
  int8: {"q": int8 [..., in, out], "s": f32 [..., out]}           per output channel
  int4: {"q": int4 [..., in, out], "s": bf16 [..., in/G, out]}    per group of G inputs
Embedding tables (row lookup) use {"q": int8 [V, D], "s": f32 [V, D/32]} (Q8_0-like groups).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

GROUP = 32          # int4 group size along the input dim (Q4_0/Q4_K use 32)


def encode_matmul(w: np.ndarray, mode: str, act_dtype):
    """w: float32 [..., in, out] -> stored form (numpy)."""
    if mode == "int8":
        amax = np.max(np.abs(w), axis=-2)
        s = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(w / s[..., None, :]), -127, 127).astype(np.int8)
        return {"q": q, "s": s}
    if mode == "int4":
        n_in = w.shape[-2]
        g = GROUP if n_in % GROUP == 0 else (32 if n_in % 32 == 0 else n_in)
        wg = w.reshape(*w.shape[:-2], n_in // g, g, w.shape[-1])
        amax = np.max(np.abs(wg), axis=-2)                       # [..., in/g, out]
        s = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(wg / s[..., None, :]), -8, 7).astype(np.int8)
        return {"q": q.reshape(w.shape), "s": s.astype(ml_dtypes.bfloat16), "int4": True}
    return w.astype(act_dtype)


ROW_GROUP = 32


def encode_rows(w: np.ndarray, mode: str, act_dtype):
    """Embedding table [V, D] for row lookup: int8 with one scale per 32 values (like Q8_0)."""
    if mode in ("int8", "int4"):
        V, Dm = w.shape
        g = ROW_GROUP if Dm % ROW_GROUP == 0 else Dm
        wg = w.reshape(V, Dm // g, g)
        amax = np.max(np.abs(wg), axis=-1)
        s = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(wg / s[..., None]), -127, 127).astype(np.int8).reshape(V, Dm)
        return {"q": q, "s": s}
    return w.astype(act_dtype)


def _rows_deq(q, s, dtype):
    g = q.shape[-1] // s.shape[-1]
    qg = q.astype(jnp.float32).reshape(*q.shape[:-1], s.shape[-1], g)
    return (qg * s.astype(jnp.float32)[..., None]).reshape(q.shape).astype(dtype)


def dequant(w, dtype):
    """Materialize [..., in, out] in `dtype` (XLA fuses this into the consumer)."""
    if not isinstance(w, dict):
        return w.astype(dtype)
    q, s = w["q"], w["s"]
    if s.ndim == q.ndim:                                         # int4 groups
        n_in, n_g = q.shape[-2], s.shape[-2]
        qg = q.astype(dtype).reshape(*q.shape[:-2], n_g, n_in // n_g, q.shape[-1])
        return (qg * s.astype(dtype)[..., None, :]).reshape(q.shape)
    return q.astype(dtype) * s.astype(dtype)[..., None, :]


def _mm32(x, w):
    if isinstance(w, dict) and "base" in w:                      # runtime LoRA (llama.cpp build_lora_mm)
        y = _mm32(x, w["base"])
        xa = jnp.einsum("...i,ir->...r", x.astype(jnp.float32), w["lora_a"].astype(jnp.float32),
                        preferred_element_type=jnp.float32)
        return y + jnp.einsum("...r,ro->...o", xa, w["lora_b"].astype(jnp.float32),
                              preferred_element_type=jnp.float32)
    if isinstance(w, dict) and w["s"].ndim == 1:                 # int8: scale after the dot
        y = jnp.einsum("...i,io->...o", x, w["q"].astype(x.dtype),
                       preferred_element_type=jnp.float32)
        return y * w["s"]
    return jnp.einsum("...i,io->...o", x, dequant(w, x.dtype), preferred_element_type=jnp.float32)


def mm(x, w):
    """x [..., in] @ w [in, out] with f32 accumulation. `w` may carry a LoRA (base + B A)."""
    return _mm32(x, w).astype(x.dtype)


def take_rows(table, ids, dtype):
    if isinstance(table, dict):
        return _rows_deq(jnp.take(table["q"], ids, axis=0), jnp.take(table["s"], ids, axis=0), dtype)
    return jnp.take(table, ids, axis=0).astype(dtype)


def mm_rows_t(x, table):
    """x [..., D] @ table[V, D].T (tied output head)."""
    if isinstance(table, dict):
        return jnp.einsum("...d,vd->...v", x, _rows_deq(table["q"], table["s"], x.dtype),
                          preferred_element_type=jnp.float32)
    return jnp.einsum("...d,vd->...v", x, table.astype(x.dtype), preferred_element_type=jnp.float32)


def to_device_dtype(arr, meta_int4: bool):
    """numpy int8 holding int4 values -> jnp.int4 on device."""
    a = jnp.asarray(arr)
    return a.astype(jnp.int4) if meta_int4 else a

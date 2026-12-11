"""Multi-chip sharding (tensor parallel for attention/FFN, expert parallel for MoE).

Layer weights are stacked [n_layers_in_segment, ...]; matmul weights are
[..., in, out]. Column-parallel: q/k/v/gate/up split on `out`; row-parallel:
o/down split on `in`; expert tensors split on the expert axis. Anything that
does not divide evenly is replicated, so every model still loads.
"""
from __future__ import annotations

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

AXIS = "tp"
COL = {"attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up", "ffn_gate_shexp", "ffn_up_shexp"}
ROW = {"attn_output", "ffn_down", "ffn_down_shexp"}
EXPERT = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"}


def make_mesh(devices=None) -> Mesh:
    devices = devices if devices is not None else jax.devices()
    return Mesh(np.array(devices), (AXIS,))


def make_shard_fn(mesh: Mesh):
    n = mesh.devices.size

    def fn(kind, path, shape, spec, layer0):
        nd = len(shape)
        rep = NamedSharding(mesh, P(*([None] * nd)))
        if kind != "layer" or n == 1:
            return rep
        key, sub = path[0], (path[1] if len(path) > 1 else None)
        base = key.split(".")[0]
        cfg = spec.layers[layer0]
        heads_ok = cfg.n_head % n == 0 and cfg.n_kv % n == 0 and cfg.kv_source < 0
        if base in EXPERT and shape[1] % n == 0:
            return NamedSharding(mesh, P(None, AXIS, *([None] * (nd - 2))))
        if key in COL and (heads_ok or base.startswith("ffn")) and shape[-1] % n == 0:
            return NamedSharding(mesh, P(*([None] * (nd - 1)), AXIS))
        if key in ROW and (heads_ok or base.startswith("ffn")) and sub in (None, "q"):
            dim = nd - 2
            if shape[dim] % n == 0:
                return NamedSharding(mesh, P(*([None] * dim), AXIS, None))
        if key in ROW and sub == "s" and nd >= 3 and shape[-2] % n == 0:      # int4 group scales
            return NamedSharding(mesh, P(*([None] * (nd - 2)), AXIS, None))
        if key in {"attn_q.bias", "attn_k.bias", "attn_v.bias"} and heads_ok and shape[-1] % n == 0:
            return NamedSharding(mesh, P(None, AXIS))
        return rep

    return fn


def cache_sharding(mesh: Mesh, spec, a, shape):
    n = mesh.devices.size
    cfg = spec.layers[a]
    if n > 1 and cfg.n_kv % n == 0 and cfg.n_head % n == 0:
        return NamedSharding(mesh, P(None, None, None, AXIS, None))
    return NamedSharding(mesh, P())

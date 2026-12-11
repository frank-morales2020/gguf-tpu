"""Pure-JAX transformer driven by ModelSpec / LayerCfg (mirrors llama.cpp graphs).

Layers are grouped into segments of consecutive identical layers; each segment's
weights are stacked and run with lax.scan, so TPU compile time stays small.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .quant import mm, mm_rows_t, take_rows
from .spec import (GATE_SIGMOID, GATE_SOFTMAX, GATE_SOFTMAX_WEIGHT, GATE_SQRT_SOFTPLUS,
                   LayerCfg, ModelSpec, RopeCfg)


# ------------------------------------------------------------------ basics
def rms_norm(x, w, eps):
    xf = x.astype(jnp.float32)
    xf = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    if w is not None:
        xf = xf * w.astype(jnp.float32)
    return xf.astype(x.dtype)


def gelu(x):
    return jax.nn.gelu(x, approximate=True)      # ggml_gelu is the tanh approximation


def rope_cos_sin(rc: RopeCfg, positions, freqs=None):
    """ggml_rope_ext with YaRN (ggml-cpu/ops.cpp rope_yarn). positions (B, T)."""
    half = rc.n_rot // 2
    i = jnp.arange(half, dtype=jnp.float32)
    theta_extrap = positions.astype(jnp.float32)[..., None] * (rc.base ** (-2.0 * i / rc.n_rot))
    if freqs is not None:
        theta_extrap = theta_extrap / freqs.astype(jnp.float32)[:half]
    theta = rc.freq_scale * theta_extrap
    mscale = rc.attn_factor
    if rc.ext_factor != 0.0:
        def corr(beta):
            return rc.n_rot * math.log(rc.n_ctx_orig / (beta * 2 * math.pi)) / (2 * math.log(rc.base))
        low = max(0.0, math.floor(corr(rc.beta_fast)))
        high = min(rc.n_rot - 1.0, math.ceil(corr(rc.beta_slow)))
        y = (i - low) / max(0.001, high - low)
        ramp = (1.0 - jnp.clip(y, 0.0, 1.0)) * rc.ext_factor
        theta = theta * (1 - ramp) + theta_extrap * ramp
        mscale *= 1.0 + 0.1 * math.log(1.0 / rc.freq_scale)
    return jnp.cos(theta) * mscale, jnp.sin(theta) * mscale


def apply_rope(x, cos, sin, rc: RopeCfg):
    """x (B, T, H, D): rotate the first n_rot dims."""
    if rc.kind == "none" or rc.n_rot == 0:
        return x
    rd = rc.n_rot
    xr, xp = x[..., :rd].astype(jnp.float32), x[..., rd:]
    c, s = cos[:, :, None, :], sin[:, :, None, :]
    if rc.kind == "norm":
        x1, x2 = xr[..., 0::2], xr[..., 1::2]
        out = jnp.stack([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).reshape(xr.shape)
    else:
        x1, x2 = xr[..., : rd // 2], xr[..., rd // 2:]
        out = jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    return jnp.concatenate([out.astype(x.dtype), xp], axis=-1)


def attention(q, k_cache, v_cache, positions, cfg: LayerCfg, sinks=None):
    """q (B,T,H,Dk); caches (B,S,KV,D). Causal (+ sliding window) over absolute positions."""
    B, T, H, _ = q.shape
    S, KV = k_cache.shape[1], k_cache.shape[2]
    G = H // KV
    qg = q.reshape(B, T, KV, G, q.shape[-1])
    s = jnp.einsum("btkgd,bskd->bkgts", qg, k_cache.astype(q.dtype),
                   preferred_element_type=jnp.float32) * cfg.attn_scale
    kpos = jnp.arange(S, dtype=jnp.int32)[None, None, :]
    qpos = positions[:, :, None]
    mask = kpos <= qpos
    if cfg.window:
        mask = mask & (qpos - kpos < cfg.window)
    s = jnp.where(mask[:, None, None], s, -jnp.inf)
    if sinks is not None:      # learned per-head logit that only enlarges the softmax denominator
        sk = jnp.broadcast_to(sinks.astype(jnp.float32).reshape(1, KV, G, 1, 1), (B, KV, G, T, 1))
        a = jax.nn.softmax(jnp.concatenate([s, sk], axis=-1), axis=-1)[..., :-1]
    else:
        a = jax.nn.softmax(s, axis=-1)
    o = jnp.einsum("bkgts,bskd->btkgd", a.astype(q.dtype), v_cache.astype(q.dtype),
                   preferred_element_type=jnp.float32)
    return o.reshape(B, T, H, v_cache.shape[-1]).astype(q.dtype)


# --------------------------------------------------------------------- FFN
def glu(gate, up, kind, limit=0.0):
    gf, uf = gate.astype(jnp.float32), up.astype(jnp.float32)
    if kind == "silu":
        if limit > 1e-6:
            uf = jnp.clip(uf, -limit, limit)
            return jnp.minimum(jax.nn.silu(gf), limit) * uf
        return jax.nn.silu(gf) * uf
    if kind == "gelu":
        return gelu(gf) * uf
    if kind == "swiglu_oai":
        x = jnp.minimum(gf, 7.0)
        y = jnp.clip(uf, -7.0, 7.0)
        return x * jax.nn.sigmoid(1.702 * x) * (y + 1.0)
    raise ValueError(kind)


def dense_ffn(h, p, kind, prefix=""):
    def b(name, y):
        return y + p[f"{name}.bias"].astype(y.dtype) if f"{name}.bias" in p else y
    u = b(f"ffn_up{prefix}", mm(h, p[f"ffn_up{prefix}"]))
    if f"ffn_gate{prefix}" in p:
        g = b(f"ffn_gate{prefix}", mm(h, p[f"ffn_gate{prefix}"]))
    else:                                  # fused [gate; up] (GLM-4): act(first half) * second half
        g, u = jnp.split(u, 2, axis=-1)
    return b(f"ffn_down{prefix}", mm(glu(g, u, kind).astype(h.dtype), p[f"ffn_down{prefix}"]))


def moe_ffn(h, p, cfg: LayerCfg, logits=None):
    """llama.cpp build_moe_ffn. h (B,T,D)."""
    from .quant import dequant
    B, T, D = h.shape
    x = h.reshape(B * T, D)
    N, E, K = B * T, cfg.n_expert, cfg.n_used
    if logits is None:
        logits = mm(x.astype(jnp.float32), p["ffn_gate_inp"]).astype(jnp.float32)
    logits = logits.reshape(N, E).astype(jnp.float32)
    if "ffn_gate_inp.bias" in p:
        logits = logits + p["ffn_gate_inp.bias"].astype(jnp.float32)
    if cfg.gating == GATE_SOFTMAX:
        probs = jax.nn.softmax(logits, axis=-1)
    elif cfg.gating == GATE_SIGMOID:
        probs = jax.nn.sigmoid(logits)
    elif cfg.gating == GATE_SOFTMAX_WEIGHT:
        probs = logits
    elif cfg.gating == GATE_SQRT_SOFTPLUS:
        probs = jnp.sqrt(jax.nn.softplus(logits))
    else:
        raise ValueError(cfg.gating)
    sel = probs + p["exp_probs_b.bias"].astype(jnp.float32) if "exp_probs_b.bias" in p else probs
    if cfg.n_group > 1:                   # keep only the best n_group_used expert groups
        G = cfg.n_group
        grp = sel.reshape(N, G, E // G)
        gscore = jnp.sum(jax.lax.top_k(grp, 2)[0], axis=-1)              # (N,G)
        _, gidx = jax.lax.top_k(gscore, cfg.n_group_used)
        keep = jnp.zeros((N, G), bool).at[jnp.arange(N)[:, None], gidx].set(True)
        sel = jnp.where(keep[:, :, None], grp, -jnp.inf).reshape(N, E)
    _, idx = jax.lax.top_k(sel, K)                                    # (N,K)
    w = jnp.take_along_axis(probs, idx, axis=-1)
    if cfg.gating == GATE_SOFTMAX_WEIGHT:
        w = jax.nn.softmax(w, axis=-1)
    if cfg.norm_w:
        w = w / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), 6.103515625e-5)
    if cfg.w_scale not in (0.0, 1.0):
        w = w * cfg.w_scale

    wfull = jnp.zeros((N, E), jnp.float32).at[jnp.arange(N)[:, None], idx].set(w)

    def acts(xin, pe, take=None):
        """gate/up for expert weights `pe` (one expert, or gathered (N,K,...))."""
        def mmx(name):
            if take is None:
                y = jnp.einsum("ni,io->no", xin, dequant(pe[name], xin.dtype),
                               preferred_element_type=jnp.float32)
            else:
                y = jnp.einsum("nki,nkio->nko", xin, dequant(pe[name], xin.dtype),
                               preferred_element_type=jnp.float32)
            if f"{name}.bias" in pe:
                y = y + pe[f"{name}.bias"].astype(jnp.float32)
            return y
        if "ffn_gate_up_exps" in pe:
            gu = mmx("ffn_gate_up_exps")
            f = gu.shape[-1] // 2
            g, u = gu[..., :f], gu[..., f:]
        else:
            u, g = mmx("ffn_up_exps"), mmx("ffn_gate_exps")
        return glu(g, u, cfg.moe_act, cfg.swiglu_limit).astype(h.dtype)

    names = [k for k in p if k.startswith(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
                                            "ffn_gate_up_exps"))]
    ex = {k: p[k] for k in names}
    if N * K <= E:
        # decode: gather only the selected experts' weights
        sel = jax.tree_util.tree_map(lambda a: jnp.take(a, idx, axis=0), ex)       # (N,K,...)
        a = acts(jnp.broadcast_to(x[:, None, :], (N, K, D)), sel, take=True)
        y = jnp.einsum("nkf,nkfo->nko", a, dequant(sel["ffn_down_exps"], a.dtype),
                       preferred_element_type=jnp.float32)
        if "ffn_down_exps.bias" in sel:
            y = y + sel["ffn_down_exps.bias"].astype(jnp.float32)
        out = jnp.sum(y * w[..., None], axis=1)
    else:
        # prefill: loop over experts, dequantizing one expert's weights at a time
        def step(acc, xs):
            pe, we = xs
            a = acts(x, pe)
            y = jnp.einsum("nf,fo->no", a, dequant(pe["ffn_down_exps"], a.dtype),
                           preferred_element_type=jnp.float32)
            if "ffn_down_exps.bias" in pe:
                y = y + pe["ffn_down_exps.bias"].astype(jnp.float32)
            return acc + y * we[:, None], None
        out, _ = jax.lax.scan(step, jnp.zeros((N, D), jnp.float32), (ex, wfull.T))
    return out.reshape(B, T, D).astype(h.dtype)


def _t_cond(spec: ModelSpec):
    half = spec.n_embd // 2
    i = jnp.arange(half, dtype=jnp.float32)
    freq = jnp.exp(-math.log(10000.0) * i / half) * spec.ada_delay
    return jnp.concatenate([jnp.cos(freq), jnp.sin(freq)])


# ------------------------------------------------------------------- layer
def layer_forward(cfg: LayerCfg, spec: ModelSpec, p, x, kc, vc, start_pos, positions,
                  rope_tabs, ple_in, shared_kv):
    B, T, _ = x.shape
    eps, dt = spec.eps, x.dtype
    H, KV, Dk, Dv = cfg.n_head, cfg.n_kv, cfg.d_k, cfg.d_v
    cos, sin = rope_tabs

    h = rms_norm(x, p["attn_norm"], eps)
    if "attn_kv_a_mqa" in p:
        q, k, v = mla_qkv(cfg, p, h, cos, sin, eps)
        if cfg.attn_temp_scale:
            sc = jnp.log(jnp.floor(positions.astype(jnp.float32) / cfg.attn_temp_floor) + 1.0) \
                * cfg.attn_temp_scale + 1.0
            q = (q.astype(jnp.float32) * sc[:, :, None, None]).astype(dt)

        def write(c, new, pos):
            return jax.lax.dynamic_update_slice(c, new.astype(c.dtype), (pos, 0, 0))
        kc = jax.vmap(write)(kc, k, start_pos)
        vc = jax.vmap(write)(vc, v, start_pos)
        o = attention(q, kc, vc, positions, cfg)
        x = x + mm(o.reshape(B, T, H * Dv), p["attn_output"])
        return _ffn_and_rest(cfg, spec, p, x, ple_in) + (kc, vc)
    if "attn_qkv" in p:
        qkv = mm(h, p["attn_qkv"])
        if "attn_qkv.bias" in p:
            qkv = qkv + p["attn_qkv.bias"].astype(dt)
        q, k, v = jnp.split(qkv, [H * Dk, H * Dk + KV * Dk], axis=-1)
    else:
        q = mm(h, p["attn_q"])
        k = mm(h, p["attn_k"]) if "attn_k" in p else None
        v = mm(h, p["attn_v"]) if "attn_v" in p else None
    if "attn_q.bias" in p:
        q = q + p["attn_q.bias"].astype(dt)
    q = q.reshape(B, T, H, Dk)
    if "attn_q_norm" in p:
        q = rms_norm(q, p["attn_q_norm"], eps)
    q = apply_rope(q, cos, sin, cfg.rope)
    if cfg.attn_temp_scale:
        sc = jnp.log(jnp.floor(positions.astype(jnp.float32) / cfg.attn_temp_floor) + 1.0) \
            * cfg.attn_temp_scale + 1.0
        q = (q.astype(jnp.float32) * sc[:, :, None, None]).astype(dt)

    if shared_kv is None:
        if v is None:
            v = k                                    # Gemma 4: no v_proj -> V = K (pre-norm)
        if "attn_k.bias" in p:
            k = k + p["attn_k.bias"].astype(dt)
        if "attn_v.bias" in p:
            v = v + p["attn_v.bias"].astype(dt)
        k = k.reshape(B, T, KV, Dk)
        v = v.reshape(B, T, KV, Dv)
        if "attn_k_norm" in p:
            k = rms_norm(k, p["attn_k_norm"], eps)
        if cfg.v_norm:
            v = rms_norm(v, None, eps)
        k = apply_rope(k, cos, sin, cfg.rope)

        def write(c, new, pos):
            return jax.lax.dynamic_update_slice(c, new.astype(c.dtype), (pos, 0, 0))
        kc = jax.vmap(write)(kc, k, start_pos)
        vc = jax.vmap(write)(vc, v, start_pos)
        k_all, v_all = kc, vc
    else:
        k_all, v_all = shared_kv

    o = attention(q, k_all, v_all, positions, cfg, p.get("attn_sinks"))
    o = mm(o.reshape(B, T, H * Dv), p["attn_output"])
    if "attn_output.bias" in p:
        o = o + p["attn_output.bias"].astype(dt)
    if cfg.ffn_norm_key != "post_attention_norm" and "post_attention_norm" in p:
        o = rms_norm(o, p["post_attention_norm"], eps)
    x = x + o
    return _ffn_and_rest(cfg, spec, p, x, ple_in) + (kc, vc)


def mla_qkv(cfg: LayerCfg, p, h, cos, sin, eps):
    """DeepSeek MLA, decompressed form. Rope part is placed first in each head
    (q.k is order-independent as long as Q and K agree)."""
    from .quant import dequant
    B, T, _ = h.shape
    H, Dk, Dv, R = cfg.n_head, cfg.d_k, cfg.d_v, cfg.rope.n_rot
    dt = h.dtype
    if "attn_q" in p:
        q = mm(h, p["attn_q"])
    else:
        q = mm(rms_norm(mm(h, p["attn_q_a"]), p["attn_q_a_norm"], eps), p["attn_q_b"])
    q = q.reshape(B, T, H, Dk)
    q_nope, q_pe = q[..., : Dk - R], q[..., Dk - R:]
    kv_pe = mm(h, p["attn_kv_a_mqa"])
    lora = kv_pe.shape[-1] - R
    kv, k_pe = kv_pe[..., :lora], kv_pe[..., lora:].reshape(B, T, 1, R)
    kv = rms_norm(kv, p["attn_kv_a_norm"], eps)
    rc = cfg.rope
    q_pe = apply_rope(q_pe, cos, sin, rc)
    k_pe = apply_rope(k_pe, cos, sin, rc)
    if "attn_kv_b" in p:
        kvb = mm(kv, p["attn_kv_b"]).reshape(B, T, H, Dk - R + Dv)
        k_nope, v = kvb[..., : Dk - R], kvb[..., Dk - R:]
    else:                         # split form: wk_b [H, nope, lora], wv_b [H, lora, Dv]
        k_nope = jnp.einsum("btr,hnr->bthn", kv, dequant(p["attn_k_b"], dt),
                            preferred_element_type=jnp.float32).astype(dt)
        v = jnp.einsum("btr,hrd->bthd", kv, dequant(p["attn_v_b"], dt),
                       preferred_element_type=jnp.float32).astype(dt)
    q = jnp.concatenate([q_pe, q_nope], axis=-1)
    k = jnp.concatenate([jnp.broadcast_to(k_pe, (B, T, H, R)).astype(dt), k_nope], axis=-1)
    return q, k, v


def _ffn_and_rest(cfg: LayerCfg, spec: ModelSpec, p, x, ple_in):
    eps, dt = spec.eps, x.dtype
    # ---- feed-forward
    if cfg.ffn == "gemma4_moe":
        attn_out = x
        mlp = dense_ffn(rms_norm(attn_out, p["ffn_norm"], eps), p, cfg.act)
        mlp = rms_norm(mlp, p["post_ffw_norm_1"], eps)
        cur = rms_norm(attn_out, p["pre_ffw_norm_2"], eps)
        tmp = rms_norm(attn_out, None, eps).astype(jnp.float32) / math.sqrt(spec.n_embd)
        tmp = tmp * p["ffn_gate_inp.scale"].astype(jnp.float32)
        logits = mm(tmp, p["ffn_gate_inp"])
        moe = rms_norm(moe_ffn(cur, p, cfg, logits), p["post_ffw_norm_2"], eps)
        f = mlp + moe
    else:
        h = rms_norm(x, p[cfg.ffn_norm_key], eps)
        if "ffn_norm_ada_down" in p:                       # Voxtral realtime ada-norm
            t = _t_cond(spec).astype(dt)
            ada = mm(jax.nn.gelu(mm(t, p["ffn_norm_ada_down"]).astype(jnp.float32),
                                 approximate=False).astype(dt), p["ffn_norm_ada_up"])
            h = h + h * ada
        if cfg.ffn == "moe":
            f = moe_ffn(h, p, cfg)
            if "ffn_up_shexp" in p:
                f = f + dense_ffn(h, p, "silu", "_shexp")
        else:
            f = dense_ffn(h, p, cfg.act)
    if "post_ffw_norm" in p:
        f = rms_norm(f, p["post_ffw_norm"], eps)
    x = x + f

    if cfg.ple:
        pe_in = x
        g = gelu(mm(x, p["inp_gate"]).astype(jnp.float32)).astype(dt) * ple_in.astype(dt)
        x = pe_in + rms_norm(mm(g, p["proj"]), p["post_norm"], eps)
    if "layer_output_scale" in p:
        x = (x.astype(jnp.float32) * p["layer_output_scale"].astype(jnp.float32)).astype(dt)
    return (x,)


# ------------------------------------------------------------------- model
def forward(params, cache, tokens, start_pos, spec: ModelSpec, segments):
    """tokens (B,T) int32, start_pos (B,) int32. Returns logits (B,T,V) f32, new cache.

    segments: tuple of (start, end) layer ranges; params["segments"][i] holds the
    stacked weights and cache["segments"][i] the KV cache (None for shared-KV).
    """
    B, T = tokens.shape
    dt = cache["dtype_probe"].dtype
    x = take_rows(params["token_embd"], tokens, dt)
    if spec.embed_scale != 1.0:
        x = (x.astype(jnp.float32) * spec.embed_scale).astype(dt)
    positions = start_pos[:, None] + jnp.arange(T, dtype=jnp.int32)[None, :]

    ple = None
    if spec.ple_dim:
        L, P = spec.n_layers, spec.ple_dim
        pe = take_rows(params["per_layer_token_embd"], tokens, jnp.float32)
        pe = pe * (math.sqrt(P) / math.sqrt(2.0))
        proj = mm(x, params["per_layer_model_proj"]).astype(jnp.float32).reshape(B, T, L, P)
        proj = rms_norm(proj, params["per_layer_proj_norm"].astype(jnp.float32) / math.sqrt(2.0),
                        spec.eps * spec.n_embd)
        ple = (proj + pe.reshape(B, T, L, P)).astype(dt)

    # rope tables per distinct RopeCfg
    tabs = {}
    for cfg in spec.layers:
        if cfg.rope not in tabs:
            fr = params.get("rope_freqs") if cfg.rope.use_freqs else None
            tabs[cfg.rope] = rope_cos_sin(cfg.rope, positions, fr)

    sources = {c.kv_source for c in spec.layers if c.kv_source >= 0}
    src_kv = {}
    new_segs = []
    for si, (a, b) in enumerate(segments):
        cfg = spec.layers[a]
        p_seg = params["segments"][si]
        c_seg = cache["segments"][si]
        ple_seg = None if ple is None else jnp.moveaxis(ple[:, :, a:b], 2, 0)
        shared = src_kv[cfg.kv_source] if cfg.kv_source >= 0 else None

        def body(x, xs, cfg=cfg, shared=shared):
            p, kc, vc, pl = xs
            x, kc, vc = layer_forward(cfg, spec, p, x, kc, vc, start_pos, positions,
                                      tabs[cfg.rope], pl, shared)
            return x, (kc, vc)

        if c_seg is None:
            dummy = jnp.zeros((b - a,), jnp.int8)
            x, _ = jax.lax.scan(lambda x, xs, body=body: (body(x, (xs[0], None, None, xs[1]))[0], None),
                                x, (p_seg, ple_seg if ple_seg is not None else dummy))
            new_segs.append(None)
        else:
            x, (kn, vn) = jax.lax.scan(body, x, (p_seg, c_seg["k"], c_seg["v"], ple_seg))
            new_segs.append({"k": kn, "v": vn})
            for li in range(a, b):
                if li in sources:
                    src_kv[li] = (kn[li - a], vn[li - a])

    x = rms_norm(x, params["output_norm"], spec.eps)
    if "output" in params:
        logits = mm(x, params["output"]).astype(jnp.float32)
    else:
        logits = mm_rows_t(x, params["token_embd"])
    if spec.final_softcap:
        logits = jnp.tanh(logits / spec.final_softcap) * spec.final_softcap
    return logits, {"segments": new_segs, "dtype_probe": cache["dtype_probe"]}


def init_cache(spec: ModelSpec, segments, batch, max_len, dtype=jnp.bfloat16):
    segs = []
    for a, b in segments:
        c = spec.layers[a]
        if c.kv_source >= 0:
            segs.append(None)
        else:
            n = b - a
            segs.append({"k": jnp.zeros((n, batch, max_len, c.n_kv, c.d_k), dtype),
                         "v": jnp.zeros((n, batch, max_len, c.n_kv, c.d_v), dtype)})
    return {"segments": segs, "dtype_probe": jnp.zeros((), dtype)}

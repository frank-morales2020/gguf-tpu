"""Per-architecture model specs, mirroring llama.cpp's hparam loading.

Each builder turns GGUF metadata into a ModelSpec: global settings plus one
LayerCfg per layer. LayerCfg is hashable (static under jit); consecutive layers
with equal LayerCfg and equal weight shapes are scanned together.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .meta import HParams

# expert gating functions (llama.cpp llama_expert_gating_func_type)
GATE_SOFTMAX, GATE_SIGMOID, GATE_SOFTMAX_WEIGHT, GATE_SQRT_SOFTPLUS = 1, 2, 3, 4


@dataclass(frozen=True)
class RopeCfg:
    n_rot: int
    kind: str = "neox"            # "norm" (adjacent pairs), "neox" (halves), "none"
    base: float = 10000.0
    freq_scale: float = 1.0
    ext_factor: float = 0.0       # YaRN
    attn_factor: float = 1.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    n_ctx_orig: int = 4096
    use_freqs: bool = False       # divide frequencies by the global rope_freqs tensor
    imrope: tuple = ()            # interleaved M-RoPE sections (Qwen3-VL / Qwen3.5); text uses [p, p, p, 0]


@dataclass(frozen=True)
class LayerCfg:
    n_head: int
    n_kv: int
    d_k: int
    d_v: int
    rope: RopeCfg
    attn_scale: float
    window: int = 0               # sliding window size (0 = full attention)
    kv_source: int = -1           # >= 0: reuse that layer's KV cache (Gemma 4 shared KV)
    v_norm: bool = False          # weightless RMSNorm on V (Gemma 4)
    ffn_norm_key: str = "ffn_norm"
    ffn: str = "dense"            # "dense" | "moe" | "gemma4_moe"
    act: str = "silu"             # dense FFN activation: silu | gelu
    moe_act: str = "silu"         # silu | gelu | swiglu_oai
    n_expert: int = 0
    n_used: int = 0
    gating: int = GATE_SOFTMAX
    norm_w: bool = False
    w_scale: float = 0.0
    swiglu_limit: float = 0.0
    n_group: int = 0              # expert groups (DeepSeek-V3 / Bailing style routing)
    n_group_used: int = 0
    attn_temp_scale: float = 0.0  # Mistral 3 / Llama 4 position-dependent query scaling
    attn_temp_floor: int = 0
    ple: bool = False             # Gemma 4 per-layer embeddings
    kind: str = "attn"            # "attn" | "gdn" (Gated DeltaNet linear attention, Qwen3.5)
    q_gate: bool = False          # Qwen3.5 attention: Q projection also yields a sigmoid output gate
    gdn_hk: int = 0               # GDN key/query heads (ssm.group_count)
    gdn_hv: int = 0               # GDN value heads (ssm.time_step_rank)
    gdn_dk: int = 0               # GDN key head size (ssm.state_size)
    gdn_dv: int = 0               # GDN value head size (ssm.inner_size / gdn_hv)
    gdn_conv: int = 0             # causal conv kernel size (ssm.conv_kernel)


@dataclass(frozen=True)
class ModelSpec:
    arch: str
    n_embd: int
    vocab: int
    eps: float
    layers: tuple
    embed_scale: float = 1.0
    final_softcap: float = 0.0
    ple_dim: int = 0
    context_length: int = 4096
    ada_delay: int = -1           # Voxtral realtime: delay tokens for the ada-norm condition
    add_bos: bool = False         # llama.cpp adds BOS to raw text prompts
    bos_token_id: int | None = None
    eos_token_ids: tuple = ()

    @property
    def n_layers(self):
        return len(self.layers)


# ----------------------------------------------------------------- helpers
def _rope_globals(hp: HParams, n_rot: int, kind: str) -> RopeCfg:
    """Mirrors llama_model::load_hparams + llama_context YaRN setup."""
    stype = hp.get("rope.scaling.type", "linear")
    factor = hp.get("rope.scaling.factor", hp.get("rope.scale_linear", 0.0)) or 0.0
    freq_scale = 1.0 / factor if factor else 1.0
    if stype == "none":
        freq_scale = 1.0
    n_ctx_train = int(hp.get("context_length", 4096))
    n_ctx_orig = int(hp.get("rope.scaling.original_context_length", n_ctx_train) or n_ctx_train)

    ext = hp.get("rope.scaling.yarn_ext_factor", -1.0)
    if ext is None or ext < 0:
        ext = 1.0 if stype == "yarn" else 0.0
    attn_factor = hp.get("rope.scaling.yarn_attn_factor", 1.0)
    if ext != 0:
        def get_mscale(scale, mscale):
            return 1.0 if scale <= 1.0 else 0.1 * mscale * math.log(scale) + 1.0
        f = 1.0 / freq_scale
        log_mul = _yarn_log_mul(hp)
        if log_mul != 0.0:
            mscale = log_mul if (hp.arch == "deepseek2" and log_mul != 1.0) else 1.0
            attn_factor = get_mscale(f, mscale) / get_mscale(f, log_mul)
        else:
            attn_factor = get_mscale(f, 1.0)
        attn_factor *= 1.0 / (1.0 + 0.1 * math.log(f))
    attn_factor *= hp.get("rope.scaling.attn_factor", 1.0) or 1.0

    return RopeCfg(
        n_rot=n_rot, kind=kind, base=float(hp.get("rope.freq_base", 10000.0)),
        freq_scale=freq_scale, ext_factor=float(ext), attn_factor=float(attn_factor),
        beta_fast=float(hp.get("rope.scaling.yarn_beta_fast", 32.0)),
        beta_slow=float(hp.get("rope.scaling.yarn_beta_slow", 1.0)),
        n_ctx_orig=n_ctx_orig)


def _yarn_log_mul(hp: HParams) -> float:
    v = hp.get("rope.scaling.yarn_log_multiplier", 0.0) or 0.0
    return v / 0.1 if (hp.arch == "deepseek2" and v) else v   # llama.cpp stores 0.1*mscale_all_dim


def _swa_pattern(hp: HParams, n: int, default_pattern: int, dense_first=False):
    v = hp.get("attention.sliding_window_pattern")
    if isinstance(v, list):
        return [bool(x) for x in v[:n]]
    p = int(v) if v is not None else default_pattern
    if dense_first:
        return [p == 0 or (i % p != 0) for i in range(n)]
    return [p == 0 or (i % p < p - 1) for i in range(n)]


def _base(hp: HParams, meta: dict, tensor_names: set):
    a = hp.arch
    n = int(hp.get("block_count")) - int(hp.get("nextn_predict_layers", 0) or 0)
    n_embd = int(hp.get("embedding_length"))
    heads = [int(x) for x in hp.per_layer("attention.head_count", n, 0)]
    kv = hp.get("attention.head_count_kv")
    kvs = [int(x) for x in hp.per_layer("attention.head_count_kv", n)] if kv is not None else heads
    d_k = int(hp.get("attention.key_length", n_embd // max(heads[0], 1)))
    d_v = int(hp.get("attention.value_length", d_k))
    if "tokenizer.ggml.tokens" in meta:
        vocab = len(meta["tokenizer.ggml.tokens"])
    else:
        vocab = int(hp.get("vocab_size", 0))
    eos = [meta.get("tokenizer.ggml.eos_token_id"), meta.get("tokenizer.ggml.eot_token_id")]
    eos_extra = meta.get("tokenizer.ggml.eog_token_ids") or []
    common = dict(
        arch=a, n_embd=n_embd, vocab=vocab,
        eps=float(hp.get("attention.layer_norm_rms_epsilon", 1e-6)),
        context_length=int(hp.get("context_length", 4096)),
        bos_token_id=meta.get("tokenizer.ggml.bos_token_id"),
        add_bos=bool(meta.get("tokenizer.ggml.add_bos_token",
                              meta.get("tokenizer.ggml.model") == "llama")),
        eos_token_ids=tuple(sorted({int(x) for x in eos + list(eos_extra) if x is not None})),
    )
    return n, n_embd, heads, kvs, d_k, d_v, common


def _attn_scale(hp, d_k):
    s = hp.get("attention.scale", 0.0) or 0.0
    return float(s) if s else 1.0 / math.sqrt(d_k)


# ------------------------------------------------------------ architectures
def build_llama_like(hp, meta, names, rope_kind):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    n_rot = int(hp.get("rope.dimension_count", d_k))
    rope = _rope_globals(hp, n_rot, rope_kind)
    rope = replace(rope, use_freqs="rope_freqs.weight" in names)
    n_exp = int(hp.get("expert_count", 0) or 0)
    layers = []
    for i in range(n):
        moe = n_exp > 0 and f"blk.{i}.ffn_gate_inp.weight" in names
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope,
            attn_scale=_attn_scale(hp, d_k),
            ffn="moe" if moe else "dense",
            n_expert=n_exp if moe else 0, n_used=int(hp.get("expert_used_count", 0) or 0) if moe else 0,
            gating=int(hp.get("expert_gating_func", GATE_SOFTMAX) or GATE_SOFTMAX),
            norm_w=bool(hp.get("expert_weights_norm", True)) if hp.arch == "llama" else
                   bool(hp.get("expert_weights_norm", False)),
            w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0)))
    return ModelSpec(layers=tuple(layers), **common)


def _groups(hp):
    return dict(n_group=int(hp.get("expert_group_count", 0) or 0),
                n_group_used=int(hp.get("expert_group_used_count", 0) or 0))


def build_glm4(hp, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    rope = _rope_globals(hp, int(hp.get("rope.dimension_count", d_k)), "norm")
    layers = [LayerCfg(n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope,
                       attn_scale=1.0 / math.sqrt(d_v)) for i in range(n)]
    return ModelSpec(layers=tuple(layers), **common)


def build_mistral3(hp, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    rope = _rope_globals(hp, int(hp.get("rope.dimension_count", d_k)), "norm")
    rope = replace(rope, use_freqs="rope_freqs.weight" in names)
    temp = float(hp.get("attention.temperature_scale", 0.0) or 0.0)
    n_exp = int(hp.get("expert_count", 0) or 0)
    layers = []
    for i in range(n):
        moe = n_exp > 0
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope,
            attn_scale=_attn_scale(hp, d_v), attn_temp_scale=temp,
            attn_temp_floor=rope.n_ctx_orig if temp else 0,
            ffn="moe" if moe else "dense", n_expert=n_exp if moe else 0,
            n_used=int(hp.get("expert_used_count", 0) or 0) if moe else 0,
            gating=GATE_SOFTMAX, norm_w=True,
            w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0)))
    delay = int(hp.get("realtime_delay_tokens", 0) or 0) if "blk.0.ffn_norm_ada_down.weight" in names else -1
    return ModelSpec(layers=tuple(layers), ada_delay=delay, **common)


def build_bailingmoe2(hp, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    rope = _rope_globals(hp, int(hp.get("rope.dimension_count", d_k)), "neox")
    n_dense = int(hp.get("leading_dense_block_count", 0) or 0)
    layers = []
    for i in range(n):
        moe = i >= n_dense
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope,
            attn_scale=1.0 / math.sqrt(d_v), ffn="moe" if moe else "dense",
            n_expert=int(hp.get("expert_count")) if moe else 0,
            n_used=int(hp.get("expert_used_count")) if moe else 0,
            gating=int(hp.get("expert_gating_func", GATE_SOFTMAX)),
            norm_w=bool(hp.get("expert_weights_norm", False)),
            w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0), **_groups(hp)))
    return ModelSpec(layers=tuple(layers), **common)


def build_deepseek2(hp, meta, names):
    """DeepSeek-V2/V3-style MLA (Kimi-VL, DeepSeek-V2-Lite, ...)."""
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    d_k = int(hp.get("attention.key_length_mla", d_k))
    d_v = int(hp.get("attention.value_length_mla", d_v))
    n_rot = int(hp.get("rope.dimension_count"))
    rope = _rope_globals(hp, n_rot, "norm")
    fs = rope.freq_scale
    attn_factor_org = rope.attn_factor * (1.0 + 0.1 * math.log(1.0 / fs))
    mscale = attn_factor_org * (1.0 + 0.1 * _yarn_log_mul(hp) * math.log(1.0 / fs))
    kq_scale = mscale * mscale / math.sqrt(d_k)
    n_dense = int(hp.get("leading_dense_block_count", 0) or 0)
    gating = int(hp.get("expert_gating_func", 0) or 0) or GATE_SOFTMAX
    temp = float(hp.get("attention.temperature_scale", 0.0) or 0.0)
    layers = []
    for i in range(n):
        moe = i >= n_dense
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=heads[i], d_k=d_k, d_v=d_v, rope=rope, attn_scale=kq_scale,
            attn_temp_scale=temp, attn_temp_floor=int(hp.get("attention.temperature_length", 0) or 0),
            ffn="moe" if moe else "dense",
            n_expert=int(hp.get("expert_count")) if moe else 0,
            n_used=int(hp.get("expert_used_count")) if moe else 0, gating=gating,
            norm_w=bool(hp.get("expert_weights_norm", False)),
            w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0), **_groups(hp)))
    return ModelSpec(layers=tuple(layers), **common)


def build_deepseek(hp, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    rope = _rope_globals(hp, int(hp.get("rope.dimension_count", d_k)), "norm")
    n_dense = int(hp.get("leading_dense_block_count", 0) or 0)
    layers = []
    for i in range(n):
        moe = i >= n_dense
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope,
            attn_scale=_attn_scale(hp, d_k),
            ffn="moe" if moe else "dense",
            n_expert=int(hp.get("expert_count")) if moe else 0,
            n_used=int(hp.get("expert_used_count")) if moe else 0,
            gating=GATE_SOFTMAX, norm_w=False,
            w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0)))
    return ModelSpec(layers=tuple(layers), **common)


def build_gpt_oss(hp, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    n_rot = int(hp.get("rope.dimension_count", d_k))
    rope = _rope_globals(hp, n_rot, "neox")
    rope_swa = replace(rope, base=float(hp.get("rope.freq_base_swa", rope.base)))
    is_swa = _swa_pattern(hp, n, 2)
    n_swa = int(hp.get("attention.sliding_window"))
    layers = []
    for i in range(n):
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=kvs[i], d_k=n_rot, d_v=n_rot,
            rope=rope_swa if is_swa[i] else rope, window=n_swa if is_swa[i] else 0,
            attn_scale=1.0 / math.sqrt(n_rot), ffn_norm_key="post_attention_norm",
            ffn="moe", moe_act="swiglu_oai",
            n_expert=int(hp.get("expert_count")), n_used=int(hp.get("expert_used_count")),
            gating=GATE_SOFTMAX_WEIGHT, norm_w=False,
            w_scale=float(hp.get("expert_weights_scale", 0.0) or 0.0)))
    return ModelSpec(layers=tuple(layers), **common)


def build_gemma4(hp, meta, names):
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    is_swa = _swa_pattern(hp, n, 0)
    n_shared = int(hp.get("attention.shared_kv_layers", 0) or 0)
    kv_start = n - n_shared
    d_k_swa = int(hp.get("attention.key_length_swa", d_k))
    d_v_swa = int(hp.get("attention.value_length_swa", d_v))
    n_rot = int(hp.get("rope.dimension_count", d_k))
    n_rot_swa = int(hp.get("rope.dimension_count_swa", n_rot))
    rope_full = replace(_rope_globals(hp, n_rot, "neox"), use_freqs="rope_freqs.weight" in names)
    rope_swa = replace(_rope_globals(hp, n_rot_swa, "neox"),
                       base=float(hp.get("rope.freq_base_swa", 10000.0)), freq_scale=1.0)
    n_swa = int(hp.get("attention.sliding_window"))
    n_exp = int(hp.get("expert_count", 0) or 0)
    ple_dim = int(hp.get("embedding_length_per_layer_input", 0) or 0)
    layers = []
    for i in range(n):
        swa = is_swa[i]
        moe = f"blk.{i}.ffn_gate_inp.weight" in names
        layers.append(LayerCfg(
            n_head=heads[i], n_kv=kvs[i],
            d_k=d_k_swa if swa else d_k, d_v=d_v_swa if swa else d_v,
            rope=rope_swa if swa else rope_full, window=n_swa if swa else 0,
            attn_scale=1.0,
            kv_source=(kv_start - (2 if swa else 1)) if i >= kv_start else -1,
            v_norm=True, ffn="gemma4_moe" if moe else "dense", act="gelu", moe_act="gelu",
            n_expert=n_exp if moe else 0,
            n_used=int(hp.get("expert_used_count", 0) or 0) if moe else 0,
            gating=GATE_SOFTMAX, norm_w=True, w_scale=1.0, ple=ple_dim > 0))
    return ModelSpec(layers=tuple(layers), embed_scale=math.sqrt(n_embd),
                     final_softcap=float(hp.get("final_logit_softcapping", 0.0) or 0.0),
                     ple_dim=ple_dim, **common)


def build_qwen35(hp, meta, names):
    """Qwen3.5 dense: Gated DeltaNet layers plus gated full-attention layers
    (llama.cpp src/models/qwen35.cpp)."""
    n, n_embd, heads, kvs, d_k, d_v, common = _base(hp, meta, names)
    n_rot = int(hp.get("rope.dimension_count", d_k))
    sections = hp.get("rope.dimension_sections") or []
    sections = tuple(int(x) for x in (list(sections) + [0, 0, 0, 0])[:4])
    rope = replace(_rope_globals(hp, n_rot, "neox"), imrope=sections if any(sections) else ())
    recr = hp.get("attention.recurrent_layers")
    if isinstance(recr, list) and recr:
        is_recr = [bool(x) for x in recr[:n]]
    else:
        interval = int(hp.get("full_attention_interval", 4) or 4)
        is_recr = [(i + 1) % interval != 0 for i in range(n)]
    hv = int(hp.get("ssm.time_step_rank"))
    gdn = dict(gdn_hk=int(hp.get("ssm.group_count")), gdn_hv=hv,
               gdn_dk=int(hp.get("ssm.state_size")),
               gdn_dv=int(hp.get("ssm.inner_size")) // hv,
               gdn_conv=int(hp.get("ssm.conv_kernel")))
    layers = []
    for i in range(n):
        if is_recr[i]:
            layers.append(LayerCfg(n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v,
                                   rope=RopeCfg(n_rot=0, kind="none"), attn_scale=1.0,
                                   ffn_norm_key="post_attention_norm", kind="gdn", **gdn))
        else:
            layers.append(LayerCfg(n_head=heads[i], n_kv=kvs[i], d_k=d_k, d_v=d_v, rope=rope,
                                   attn_scale=_attn_scale(hp, d_k),
                                   ffn_norm_key="post_attention_norm", q_gate=True))
    return ModelSpec(layers=tuple(layers), **common)


BUILDERS = {
    "qwen35":  build_qwen35,
    "llama":   lambda hp, m, n: build_llama_like(hp, m, n, "norm"),
    "qwen2":   lambda hp, m, n: build_llama_like(hp, m, n, "neox"),
    "qwen3":   lambda hp, m, n: build_llama_like(hp, m, n, "neox"),
    "deepseek": build_deepseek,
    "gpt-oss": build_gpt_oss,
    "gemma4":  build_gemma4,
    "glm4":    build_glm4,
    "deepseek2": build_deepseek2,
    "mistral3": build_mistral3,
    "bailingmoe2": build_bailingmoe2,
}
SUPPORTED_ARCHS = sorted(BUILDERS)


def build_spec(meta: dict, tensor_names: set) -> ModelSpec:
    hp = HParams(meta)
    if hp.arch not in BUILDERS:
        raise NotImplementedError(
            f"Architecture '{hp.arch}' is not supported yet. Supported: {SUPPORTED_ARCHS}")
    return BUILDERS[hp.arch](hp, meta, tensor_names)

"""Per-architecture check against llama.cpp itself (needs `pip install llama-cpp-python`).

For every supported architecture this builds a tiny random model as a real GGUF
file (llama.cpp tensor names/shapes/metadata), runs it in llama.cpp on CPU and
in gguf_tpu, and compares logits + greedy decoding (KV cache, MoE gather path).

Run:  python tests/test_vs_llamacpp.py [arch ...]
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")

import gguf  # noqa: E402

Q = gguf.GGMLQuantizationType
VOCAB_PATH = os.environ.get("GGUF_TEST_VOCAB",
                            os.path.join(os.path.dirname(__file__), "data", "vocab-llama-spm.gguf"))


class Builder:
    def __init__(self, arch, seed=0):
        self.arch, self.rng = arch, np.random.default_rng(seed)
        self.kv, self.tensors = {}, {}

    def k(self, suffix, value):
        self.kv[f"{self.arch}.{suffix}"] = value

    def w(self, name, *shape, kind="mat"):
        """shape in numpy order (ggml reversed). kind: mat | norm | bias | ones"""
        r = self.rng
        if kind == "mat":
            a = r.standard_normal(shape) * (0.6 / math.sqrt(shape[-1]))
        elif kind == "norm":
            a = 1.0 + 0.1 * r.standard_normal(shape)
        elif kind == "bias":
            a = 0.1 * r.standard_normal(shape)
        elif kind == "emb":
            a = r.standard_normal(shape) * 0.5
        else:
            a = np.ones(shape)
        self.tensors[name] = a.astype(np.float32)

    def write(self, path, vocab):
        W = gguf.GGUFWriter(path, self.arch)
        for key, val in self.kv.items():
            if isinstance(val, bool):
                W.add_bool(key, val)
            elif isinstance(val, int):
                W.add_uint32(key, val)
            elif isinstance(val, float):
                W.add_float32(key, val)
            elif isinstance(val, str):
                W.add_string(key, val)
            elif isinstance(val, list):
                W.add_array(key, val)
        W.add_tokenizer_model("llama")
        W.add_token_list(vocab["tokens"])
        W.add_token_scores(vocab["scores"])
        W.add_token_types(vocab["types"])
        W.add_bos_token_id(1)
        W.add_eos_token_id(2)
        for name, a in self.tensors.items():
            W.add_tensor(name, a)
        W.write_header_to_file(); W.write_kv_data_to_file(); W.write_tensors_to_file(); W.close()


def load_vocab():
    from gguf_tpu.meta import read_metadata
    m = read_metadata(VOCAB_PATH)
    return {"tokens": m["tokenizer.ggml.tokens"], "scores": m["tokenizer.ggml.scores"],
            "types": m["tokenizer.ggml.token_type"]}


# --------------------------------------------------------------- arch zoo
D, V = 64, 32000


def common(b, n_layer, n_head=4, n_kv=2, ff=128, ctx=512, rope_base=10000.0):
    b.k("block_count", n_layer); b.k("context_length", ctx); b.k("embedding_length", D)
    b.k("feed_forward_length", ff); b.k("attention.head_count", n_head)
    b.k("attention.head_count_kv", n_kv); b.k("attention.layer_norm_rms_epsilon", 1e-5)
    b.k("rope.freq_base", rope_base)
    b.w("token_embd.weight", V, D, kind="emb")
    b.w("output_norm.weight", D, kind="norm")


def attn(b, i, n_head, n_kv, hd, bias=False, qk_norm=False):
    b.w(f"blk.{i}.attn_norm.weight", D, kind="norm")
    b.w(f"blk.{i}.attn_q.weight", n_head * hd, D)
    b.w(f"blk.{i}.attn_k.weight", n_kv * hd, D)
    b.w(f"blk.{i}.attn_v.weight", n_kv * hd, D)
    b.w(f"blk.{i}.attn_output.weight", D, n_head * hd)
    if bias:
        for x, n in (("q", n_head), ("k", n_kv), ("v", n_kv)):
            b.w(f"blk.{i}.attn_{x}.bias", n * hd, kind="bias")
    if qk_norm:
        b.w(f"blk.{i}.attn_q_norm.weight", hd, kind="norm")
        b.w(f"blk.{i}.attn_k_norm.weight", hd, kind="norm")


def dense(b, i, ff, norm="ffn_norm"):
    b.w(f"blk.{i}.{norm}.weight", D, kind="norm")
    b.w(f"blk.{i}.ffn_gate.weight", ff, D)
    b.w(f"blk.{i}.ffn_up.weight", ff, D)
    b.w(f"blk.{i}.ffn_down.weight", D, ff)


def experts(b, i, E, ff, bias=False):
    b.w(f"blk.{i}.ffn_gate_inp.weight", E, D, kind="emb")
    b.w(f"blk.{i}.ffn_gate_exps.weight", E, ff, D)
    b.w(f"blk.{i}.ffn_up_exps.weight", E, ff, D)
    b.w(f"blk.{i}.ffn_down_exps.weight", E, D, ff)
    if bias:
        b.w(f"blk.{i}.ffn_gate_inp.bias", E, kind="bias")
        b.w(f"blk.{i}.ffn_gate_exps.bias", E, ff, kind="bias")
        b.w(f"blk.{i}.ffn_up_exps.bias", E, ff, kind="bias")
        b.w(f"blk.{i}.ffn_down_exps.bias", E, D, kind="bias")


def zoo_llama():
    b = Builder("llama"); L = 3
    common(b, L); b.w("output.weight", V, D)
    b.w("rope_freqs.weight", 8, kind="norm")                 # Llama 3.1 style factors
    for i in range(L):
        attn(b, i, 4, 2, 16); dense(b, i, 128)
    return b


def zoo_mixtral():
    b = Builder("llama"); L = 2
    common(b, L); b.w("output.weight", V, D)
    b.k("expert_count", 8); b.k("expert_used_count", 2)
    for i in range(L):
        attn(b, i, 4, 2, 16)
        b.w(f"blk.{i}.ffn_norm.weight", D, kind="norm"); experts(b, i, 8, 128)
    return b


def zoo_qwen2():
    b = Builder("qwen2"); L = 2
    common(b, L)
    for i in range(L):
        attn(b, i, 4, 2, 16, bias=True); dense(b, i, 128)
    return b


def zoo_qwen3():
    b = Builder("qwen3"); L = 2
    common(b, L); b.k("attention.key_length", 32); b.k("attention.value_length", 32)
    for i in range(L):
        attn(b, i, 4, 2, 32, qk_norm=True); dense(b, i, 128)
    return b


def zoo_deepseek():
    b = Builder("deepseek"); L = 3
    common(b, L, n_head=4, n_kv=4); b.w("output.weight", V, D)
    b.k("leading_dense_block_count", 1); b.k("expert_count", 8); b.k("expert_used_count", 3)
    b.k("expert_shared_count", 2); b.k("expert_feed_forward_length", 48)
    b.k("expert_weights_scale", 1.0); b.k("rope.dimension_count", 16)
    for i in range(L):
        attn(b, i, 4, 4, 16)
        if i < 1:
            dense(b, i, 128)
        else:
            b.w(f"blk.{i}.ffn_norm.weight", D, kind="norm"); experts(b, i, 8, 48)
            b.w(f"blk.{i}.ffn_gate_shexp.weight", 96, D)
            b.w(f"blk.{i}.ffn_up_shexp.weight", 96, D)
            b.w(f"blk.{i}.ffn_down_shexp.weight", D, 96)
    return b


def zoo_gpt_oss():
    b = Builder("gpt-oss"); L = 4; hd = 16
    common(b, L, n_head=4, n_kv=2, rope_base=150000.0); b.w("output.weight", V, D)
    b.k("expert_count", 8); b.k("expert_used_count", 2); b.k("expert_feed_forward_length", 64)
    b.k("attention.sliding_window", 4); b.k("attention.key_length", hd)
    b.k("attention.value_length", hd); b.k("rope.dimension_count", hd)
    b.k("rope.scaling.type", "yarn"); b.k("rope.scaling.factor", 32.0)
    b.k("rope.scaling.original_context_length", 4096)
    for i in range(L):
        attn(b, i, 4, 2, hd, bias=True)
        b.w(f"blk.{i}.attn_output.bias", D, kind="bias")
        b.w(f"blk.{i}.attn_sinks.weight", 4, kind="emb")
        b.w(f"blk.{i}.post_attention_norm.weight", D, kind="norm")
        experts(b, i, 8, 64, bias=True)
    return b


def zoo_gemma4(moe=False):
    b = Builder("gemma4"); L = 6; P = 8
    is_swa = [True, True, True, False, True, False]   # shared layers 4,5 reuse layers 2 (swa), 3 (full)
    common(b, L, n_head=4, n_kv=2, rope_base=1000000.0)
    b.k("attention.sliding_window_pattern", is_swa)
    b.k("attention.sliding_window", 4)
    b.k("attention.shared_kv_layers", 2)
    b.k("attention.key_length", 32); b.k("attention.value_length", 32)
    b.k("attention.key_length_swa", 16); b.k("attention.value_length_swa", 16)
    b.k("rope.dimension_count", 32); b.k("rope.dimension_count_swa", 16)
    b.k("rope.freq_base_swa", 10000.0)
    b.k("embedding_length_per_layer_input", P)
    b.k("final_logit_softcapping", 30.0)
    b.w("per_layer_token_embd.weight", V, L * P, kind="emb")
    b.w("per_layer_model_proj.weight", L * P, D)
    b.w("per_layer_proj_norm.weight", P, kind="norm")
    b.w("rope_freqs.weight", 16, kind="norm")
    if moe:
        b.k("expert_count", 4); b.k("expert_used_count", 2); b.k("expert_feed_forward_length", 32)
    for i in range(L):
        hd = 16 if is_swa[i] else 32
        b.w(f"blk.{i}.attn_norm.weight", D, kind="norm")
        b.w(f"blk.{i}.attn_q.weight", 4 * hd, D)
        if i < L - 2:
            b.w(f"blk.{i}.attn_k.weight", 2 * hd, D)
            b.w(f"blk.{i}.attn_v.weight", 2 * hd, D)
            b.w(f"blk.{i}.attn_k_norm.weight", hd, kind="norm")
        b.w(f"blk.{i}.attn_q_norm.weight", hd, kind="norm")
        b.w(f"blk.{i}.attn_output.weight", D, 4 * hd)
        b.w(f"blk.{i}.post_attention_norm.weight", D, kind="norm")
        dense(b, i, 128)
        b.w(f"blk.{i}.post_ffw_norm.weight", D, kind="norm")
        if moe and i % 2 == 1:
            b.w(f"blk.{i}.ffn_gate_inp.weight", 4, D, kind="emb")
            b.w(f"blk.{i}.ffn_gate_inp.scale", D, kind="norm")
            b.w(f"blk.{i}.pre_ffw_norm_2.weight", D, kind="norm")
            b.w(f"blk.{i}.post_ffw_norm_1.weight", D, kind="norm")
            b.w(f"blk.{i}.post_ffw_norm_2.weight", D, kind="norm")
            b.w(f"blk.{i}.ffn_gate_exps.weight", 4, 32, D)
            b.w(f"blk.{i}.ffn_up_exps.weight", 4, 32, D)
            b.w(f"blk.{i}.ffn_down_exps.weight", 4, D, 32)
        b.w(f"blk.{i}.inp_gate.weight", P, D)
        b.w(f"blk.{i}.proj.weight", D, P)
        b.w(f"blk.{i}.post_norm.weight", D, kind="norm")
        b.w(f"blk.{i}.layer_output_scale.weight", 1, kind="norm")
    return b


def zoo_glm4():
    b = Builder("glm4"); L = 2
    common(b, L); b.k("rope.dimension_count", 8); b.w("output.weight", V, D)
    for i in range(L):
        attn(b, i, 4, 2, 16)
        b.w(f"blk.{i}.post_attention_norm.weight", D, kind="norm")
        b.w(f"blk.{i}.ffn_norm.weight", D, kind="norm")
        b.w(f"blk.{i}.ffn_up.weight", 256, D)
        b.w(f"blk.{i}.ffn_down.weight", D, 128)
        b.w(f"blk.{i}.post_ffw_norm.weight", D, kind="norm")
    return b


def zoo_mistral3(ada=False):
    b = Builder("mistral3"); L = 2
    common(b, L); b.w("output.weight", V, D)
    b.k("attention.temperature_scale", 0.5)
    b.k("rope.scaling.type", "yarn"); b.k("rope.scaling.factor", 4.0)
    b.k("rope.scaling.original_context_length", 8)       # small so the temperature kicks in
    if ada:
        b.k("realtime_delay_tokens", 6)
    for i in range(L):
        attn(b, i, 4, 2, 16); dense(b, i, 128)
        if ada:
            b.w(f"blk.{i}.ffn_norm_ada_down.weight", 16, D)
            b.w(f"blk.{i}.ffn_norm_ada_up.weight", D, 16)
    return b


def zoo_bailingmoe2():
    b = Builder("bailingmoe2"); L = 3
    common(b, L, n_head=4, n_kv=2); b.w("output.weight", V, D)
    b.k("leading_dense_block_count", 1); b.k("expert_count", 8); b.k("expert_used_count", 2)
    b.k("expert_shared_count", 1); b.k("expert_feed_forward_length", 32)
    b.k("expert_gating_func", 2); b.k("expert_weights_norm", True); b.k("expert_weights_scale", 2.5)
    b.k("expert_group_count", 4); b.k("expert_group_used_count", 2)
    b.k("rope.dimension_count", 8)
    for i in range(L):
        b.w(f"blk.{i}.attn_norm.weight", D, kind="norm")
        b.w(f"blk.{i}.attn_qkv.weight", D + 2 * 32, D)
        b.w(f"blk.{i}.attn_output.weight", D, D)
        b.w(f"blk.{i}.attn_q_norm.weight", 16, kind="norm")
        b.w(f"blk.{i}.attn_k_norm.weight", 16, kind="norm")
        if i < 1:
            dense(b, i, 128)
        else:
            b.w(f"blk.{i}.ffn_norm.weight", D, kind="norm"); experts(b, i, 8, 32)
            b.w(f"blk.{i}.exp_probs_b.bias", 8, kind="bias")
            b.w(f"blk.{i}.ffn_gate_shexp.weight", 32, D)
            b.w(f"blk.{i}.ffn_up_shexp.weight", 32, D)
            b.w(f"blk.{i}.ffn_down_shexp.weight", D, 32)
    return b


def zoo_deepseek2(lite=False, split=True):
    b = Builder("deepseek2"); L = 26 if lite else 3   # llama.cpp detects "lite" by layer count
    H, nope, rope, dv, lora, ql = 4, 16, 8, 16, 32, 24
    common(b, L, n_head=H, n_kv=H); b.w("output.weight", V, D)
    b.k("leading_dense_block_count", 1); b.k("expert_count", 8); b.k("expert_used_count", 2)
    b.k("expert_shared_count", 1); b.k("expert_feed_forward_length", 32)
    b.k("expert_gating_func", 2); b.k("expert_weights_norm", True); b.k("expert_weights_scale", 2.5)
    b.k("attention.kv_lora_rank", lora); b.k("rope.dimension_count", rope)
    b.k("rope.scaling.type", "yarn"); b.k("rope.scaling.factor", 40.0)
    b.k("rope.scaling.original_context_length", 4096); b.k("rope.scaling.yarn_log_multiplier", 0.0707)
    if not lite:
        b.k("attention.q_lora_rank", ql)
    if split:
        b.k("attention.key_length_mla", nope + rope); b.k("attention.value_length_mla", dv)
        b.k("attention.key_length", lora + rope); b.k("attention.value_length", lora)
        b.k("attention.head_count_kv", 1)          # MLA cache holds one shared latent "head"
    else:
        b.k("attention.key_length", nope + rope); b.k("attention.value_length", dv)
    for i in range(L):
        b.w(f"blk.{i}.attn_norm.weight", D, kind="norm")
        if lite:
            b.w(f"blk.{i}.attn_q.weight", H * (nope + rope), D)
        else:
            b.w(f"blk.{i}.attn_q_a.weight", ql, D)
            b.w(f"blk.{i}.attn_q_a_norm.weight", ql, kind="norm")
            b.w(f"blk.{i}.attn_q_b.weight", H * (nope + rope), ql)
        b.w(f"blk.{i}.attn_kv_a_mqa.weight", lora + rope, D)
        b.w(f"blk.{i}.attn_kv_a_norm.weight", lora, kind="norm")
        if split:
            b.w(f"blk.{i}.attn_k_b.weight", H, lora, nope)
            b.w(f"blk.{i}.attn_v_b.weight", H, dv, lora)
        else:
            b.w(f"blk.{i}.attn_kv_b.weight", H * (nope + dv), lora)
        b.w(f"blk.{i}.attn_output.weight", D, H * dv)
        if i < 1:
            dense(b, i, 128)
        else:
            b.w(f"blk.{i}.ffn_norm.weight", D, kind="norm"); experts(b, i, 8, 32)
            b.w(f"blk.{i}.exp_probs_b.bias", 8, kind="bias")
            b.w(f"blk.{i}.ffn_gate_shexp.weight", 32, D)
            b.w(f"blk.{i}.ffn_up_shexp.weight", 32, D)
            b.w(f"blk.{i}.ffn_down_shexp.weight", D, 32)
    return b


def zoo_qwen35(fused=False):
    """Qwen3.5: Gated DeltaNet layers + gated full attention (IMROPE, partial rotary)."""
    b = Builder("qwen35"); L, H, KV, hd = 4, 4, 2, 16
    Hk, Hv, Dk, K = 2, 4, 16, 4                       # GDN: key heads, value heads, head size, conv
    Dv = Dk
    common(b, L, n_head=H, n_kv=KV)
    b.k("attention.key_length", hd); b.k("attention.value_length", hd)
    b.k("rope.dimension_count", 8)                    # partial rotary (8 of 16 dims)
    b.k("rope.dimension_sections", [1, 1, 1, 1])      # sector 3 -> 'e' section (position 0)
    b.k("full_attention_interval", 2)                 # gdn, attn, gdn, attn
    b.k("ssm.conv_kernel", K); b.k("ssm.state_size", Dk); b.k("ssm.group_count", Hk)
    b.k("ssm.time_step_rank", Hv); b.k("ssm.inner_size", Hv * Dv)
    b.w("output.weight", V, D)
    C = 2 * Hk * Dk + Hv * Dv
    for i in range(L):
        b.w(f"blk.{i}.attn_norm.weight", D, kind="norm")
        if (i + 1) % 2 != 0:                          # Gated DeltaNet layer
            if fused:
                b.w(f"blk.{i}.attn_qkv_gate.weight", C + Hv * Dv, D)
                b.w(f"blk.{i}.ssm_beta_alpha.weight", 2 * Hv, D)
            else:
                b.w(f"blk.{i}.attn_qkv.weight", C, D)
                b.w(f"blk.{i}.attn_gate.weight", Hv * Dv, D)
                b.w(f"blk.{i}.ssm_beta.weight", Hv, D)
                b.w(f"blk.{i}.ssm_alpha.weight", Hv, D)
            b.w(f"blk.{i}.ssm_conv1d.weight", C, K)
            b.w(f"blk.{i}.ssm_dt.bias", Hv, kind="bias")
            b.tensors[f"blk.{i}.ssm_a"] = (-np.exp(0.5 * b.rng.standard_normal(Hv))).astype(np.float32)
            b.w(f"blk.{i}.ssm_norm.weight", Dv, kind="norm")
            b.w(f"blk.{i}.ssm_out.weight", D, Hv * Dv)
        else:                                         # gated attention layer
            b.w(f"blk.{i}.attn_q.weight", 2 * H * hd, D)
            b.w(f"blk.{i}.attn_k.weight", KV * hd, D)
            b.w(f"blk.{i}.attn_v.weight", KV * hd, D)
            b.w(f"blk.{i}.attn_output.weight", D, H * hd)
            b.w(f"blk.{i}.attn_q_norm.weight", hd, kind="norm")
            b.w(f"blk.{i}.attn_k_norm.weight", hd, kind="norm")
        dense(b, i, 128, norm="post_attention_norm")
    return b


ZOO = {
    "qwen35": zoo_qwen35, "qwen35-fused": lambda: zoo_qwen35(fused=True),
    "llama": zoo_llama, "mixtral": zoo_mixtral, "qwen2": zoo_qwen2, "qwen3": zoo_qwen3,
    "deepseek": zoo_deepseek, "gpt-oss": zoo_gpt_oss,
    "gemma4": zoo_gemma4, "gemma4-moe": lambda: zoo_gemma4(moe=True),
    "glm4": zoo_glm4, "mistral3": zoo_mistral3, "voxtral": lambda: zoo_mistral3(ada=True),
    "bailingmoe2": zoo_bailingmoe2,
    "deepseek2": zoo_deepseek2, "deepseek2-lite": lambda: zoo_deepseek2(lite=True),
    "deepseek2-kvb": lambda: zoo_deepseek2(split=False),
}


DEEP = {"deepseek2-lite"}


# ------------------------------------------------------------------- run
def run(names):
    from llama_cpp import Llama

    from gguf_tpu import GGUFModel
    vocab = load_vocab()
    tmp = tempfile.mkdtemp()
    ids = [1, 450, 7483, 310, 3444, 338, 263, 2217, 5094, 29889, 13, 4013, 338, 263, 1243, 29871]
    fails = 0
    for name in names:
        path = os.path.join(tmp, f"{name}.gguf")
        ZOO[name]().write(path, vocab)
        try:
            llm = Llama(model_path=path, n_ctx=64, logits_all=True, verbose=False,
                        type_k=0, type_v=0, flash_attn=False)
        except Exception as e:
            print(f"ERROR {name}: llama.cpp could not load the test model: {e}")
            fails += 1
            continue
        llm.eval(ids)
        want = np.array(llm.scores[:len(ids)], dtype=np.float64)
        llm.reset(); llm.eval(ids[:5])
        ref_gen = []
        for _ in range(8):
            t = int(np.argmax(llm.scores[llm.n_tokens - 1])); ref_gen.append(t); llm.eval([t])
        modes = (("float32", 0.99999), ("bf16", 0.999), ("int8", 0.998), ("int4", 0.98))
        if name in DEEP:          # 26 random MoE layers amplify rounding chaotically; exactness only
            modes = modes[:1]
        for dtype, cos_tol in modes:
            m = GGUFModel.from_file(path, weight_dtype=dtype, max_seq_len=64,
                                    load_tokenizer=False, verbose=False, shard=dtype == "bf16")
            got = m.logits(ids).astype(np.float64)
            cos = min(float((g @ w) / np.linalg.norm(g) / np.linalg.norm(w)) for g, w in zip(got, want))
            top1 = float((got.argmax(-1) == want.argmax(-1)).mean())
            ok = cos >= cos_tol
            line = f"{'PASS' if ok else 'FAIL'}  {name:11s} {dtype:7s} min_cos={cos:.6f} top1={top1:.0%}"
            if dtype == "float32":
                gen = list(m.stream(ids[:5], 8, temperature=0.0, stop_ids=[]))
                gok = gen == ref_gen
                ok = ok and gok
                line = line.replace("PASS", "PASS" if ok else "FAIL") + \
                    f"  greedy {'same' if gok else f'DIFF {gen} vs {ref_gen}'}"
            if m.mesh is not None:
                line += "  [2-device sharded]"
            fails += not ok
            print(line, flush=True)
        llm.close() if hasattr(llm, "close") else None
    print("\nALL PASSED" if not fails else f"\n{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    names = sys.argv[1:] or list(ZOO)
    sys.exit(1 if run(names) else 0)

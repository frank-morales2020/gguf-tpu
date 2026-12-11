"""End-to-end check: tiny random models -> GGUF file -> gguf_tpu, compared with an
independent NumPy implementation that follows Hugging Face's math (HF weight layout,
rotate_half RoPE). For 'llama' this also verifies we handle llama.cpp's q/k permutation.

Run:  python tests/test_against_reference.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")

import gguf  # noqa: E402
import jax  # noqa: E402
from gguf import quants  # noqa: E402

from gguf_tpu import GGUFModel  # noqa: E402

Q = gguf.GGMLQuantizationType


# ----------------------------------------------------------- tensor writing
def _random_kquant_bytes(rows, cols, qtype, rng):
    """Random but valid K-quant blocks (gguf-py can't quantize to K-quants)."""
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    nb = rows * cols // block
    b = rng.integers(0, 256, size=(nb, size), dtype=np.uint8)
    # pick super-block scales so weights have a realistic size (std ~0.05)
    small = lambda v: np.full((nb,), v, np.float16).view(np.uint8).reshape(nb, 2)  # noqa: E731
    if qtype == Q.Q4_K:          # d, dmin at the start
        b[:, 0:2], b[:, 2:4] = small(0.002), small(0.002)
    elif qtype == Q.Q6_K:        # d at the end (int8 sub-scales * 6-bit values)
        b[:, -2:] = small(0.00005)
    return b.reshape(rows, cols // block * size)


def encode(w, qtype, rng):
    """Return (bytes-or-array to write, dequantized float32 copy the file really holds)."""
    if qtype == Q.F32:
        return w.astype(np.float32), w.astype(np.float32)
    if qtype in (Q.Q4_K, Q.Q6_K):
        data = _random_kquant_bytes(w.shape[0], w.shape[1], qtype, rng)
    else:
        data = quants.quantize(w.astype(np.float32), qtype)
    return data, quants.dequantize(data, qtype).astype(np.float32)


def llama_permute(w, n_head):
    """Exactly what llama.cpp's convert_hf_to_gguf.py does to Llama q/k weights."""
    return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
             .swapaxes(1, 2).reshape(w.shape))


def llama_unpermute(w, n_head):
    return (w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:])
             .swapaxes(1, 2).reshape(w.shape))


def build(path, arch, c, qtype, tied, seed=0):
    rng = np.random.default_rng(seed)
    D, H, KV, Dh, F, L, V = c["D"], c["H"], c["KV"], c["Dh"], c["F"], c["L"], c["V"]
    r = lambda *s, sc=0.08: (rng.standard_normal(s) * sc).astype(np.float32)  # noqa: E731
    W = gguf.GGUFWriter(path, arch)
    W.add_block_count(L); W.add_context_length(512); W.add_embedding_length(D)
    W.add_feed_forward_length(F); W.add_head_count(H); W.add_head_count_kv(KV)
    W.add_layer_norm_rms_eps(1e-5); W.add_rope_freq_base(10000.0)
    if Dh != D // H:
        W.add_key_length(Dh); W.add_value_length(Dh)

    ref = {"layers": []}                     # HF-layout dequantized weights for the reference
    def put(name, w, qt):
        data, deq = encode(w, qt, rng)
        if qt in (Q.F32,) or data.dtype == np.float32:
            W.add_tensor(name, data)
        else:
            W.add_tensor(name, data, raw_dtype=qt)
        return deq

    ref["embed"] = put("token_embd.weight", r(V, D, sc=0.5), Q.F32 if qtype == Q.F32 else Q.Q8_0)
    ref["final_norm"] = put("output_norm.weight", 1 + r(D), Q.F32)
    ref["lm_head"] = None if tied else put("output.weight", r(V, D), qtype)
    for i in range(L):
        p = {}
        p["attn_norm"] = put(f"blk.{i}.attn_norm.weight", 1 + r(D), Q.F32)
        wq, wk = r(H * Dh, D), r(KV * Dh, D)
        if arch == "llama":   # store permuted, keep HF layout for reference
            p["wq"] = llama_unpermute(put(f"blk.{i}.attn_q.weight", llama_permute(wq, H), qtype), H)
            p["wk"] = llama_unpermute(put(f"blk.{i}.attn_k.weight", llama_permute(wk, KV), qtype), KV)
        else:
            p["wq"] = put(f"blk.{i}.attn_q.weight", wq, qtype)
            p["wk"] = put(f"blk.{i}.attn_k.weight", wk, qtype)
        p["wv"] = put(f"blk.{i}.attn_v.weight", r(KV * Dh, D), qtype)
        p["wo"] = put(f"blk.{i}.attn_output.weight", r(D, H * Dh), qtype)
        if arch == "qwen2":
            p["bq"] = put(f"blk.{i}.attn_q.bias", r(H * Dh, sc=0.3), Q.F32)
            p["bk"] = put(f"blk.{i}.attn_k.bias", r(KV * Dh, sc=0.3), Q.F32)
            p["bv"] = put(f"blk.{i}.attn_v.bias", r(KV * Dh, sc=0.3), Q.F32)
        if arch == "qwen3":
            p["q_norm"] = put(f"blk.{i}.attn_q_norm.weight", 1 + r(Dh), Q.F32)
            p["k_norm"] = put(f"blk.{i}.attn_k_norm.weight", 1 + r(Dh), Q.F32)
        p["ffn_norm"] = put(f"blk.{i}.ffn_norm.weight", 1 + r(D), Q.F32)
        p["w_gate"] = put(f"blk.{i}.ffn_gate.weight", r(F, D), qtype)
        p["w_up"] = put(f"blk.{i}.ffn_up.weight", r(F, D), qtype)
        p["w_down"] = put(f"blk.{i}.ffn_down.weight", r(D, F), qtype)
        ref["layers"].append(p)
    W.write_header_to_file(); W.write_kv_data_to_file(); W.write_tensors_to_file(); W.close()
    return ref


# ------------------------------------------------------- NumPy HF reference
def reference_logits(ref, ids, c, eps=1e-5, theta=10000.0):
    D, H, KV, Dh = c["D"], c["H"], c["KV"], c["Dh"]
    G = H // KV
    T = len(ids)
    norm = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w  # noqa: E731
    inv = 1.0 / theta ** (np.arange(0, Dh, 2) / Dh)
    ang = np.arange(T)[:, None] * inv[None]
    cos, sin = np.concatenate([np.cos(ang)] * 2, -1), np.concatenate([np.sin(ang)] * 2, -1)
    rot = lambda x: np.concatenate([-x[..., Dh // 2:], x[..., :Dh // 2]], -1)  # noqa: E731
    rope = lambda x: x * cos[:, None] + rot(x) * sin[:, None]  # noqa: E731
    x = ref["embed"][ids].astype(np.float64)
    causal = np.tril(np.ones((T, T), bool))
    for p in ref["layers"]:
        h = norm(x, p["attn_norm"])
        q, k, v = h @ p["wq"].T, h @ p["wk"].T, h @ p["wv"].T
        if "bq" in p:
            q, k, v = q + p["bq"], k + p["bk"], v + p["bv"]
        q, k, v = q.reshape(T, H, Dh), k.reshape(T, KV, Dh), v.reshape(T, KV, Dh)
        if "q_norm" in p:
            q, k = norm(q, p["q_norm"]), norm(k, p["k_norm"])
        q, k = rope(q), rope(k)
        k, v = np.repeat(k, G, axis=1), np.repeat(v, G, axis=1)
        s = np.einsum("thd,shd->hts", q, k) / np.sqrt(Dh)
        s = np.where(causal[None], s, -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        x = x + np.einsum("hts,shd->thd", a, v).reshape(T, H * Dh) @ p["wo"].T
        h = norm(x, p["ffn_norm"])
        g = h @ p["w_gate"].T
        x = x + ((g / (1 + np.exp(-g))) * (h @ p["w_up"].T)) @ p["w_down"].T
    x = norm(x, ref["final_norm"])
    return x @ (ref["embed"] if ref["lm_head"] is None else ref["lm_head"]).T


# ------------------------------------------------------------------- tests
SMALL = dict(D=64, H=4, KV=2, Dh=16, F=128, L=3, V=96)
KQ = dict(D=256, H=8, KV=2, Dh=32, F=512, L=2, V=128)     # 256-multiples for K-quants
QWEN3 = dict(D=64, H=4, KV=2, Dh=32, F=128, L=2, V=96)    # head_dim != D/H

CASES = [
    ("llama", SMALL, Q.F32, False),
    ("llama", SMALL, Q.Q8_0, True),
    ("llama", SMALL, Q.Q4_0, False),
    ("llama", KQ, Q.Q4_K, False),
    ("llama", KQ, Q.Q6_K, True),
    ("qwen2", SMALL, Q.Q8_0, True),
    ("qwen3", QWEN3, Q.F16, True),
]


def run():
    print("JAX devices:", jax.devices())
    tmp = tempfile.mkdtemp()
    ids = [3, 17, 42, 8, 91 % 96, 5, 64, 12, 33, 7, 1]
    failures = 0
    for arch, c, qt, tied in CASES:
        path = os.path.join(tmp, f"{arch}_{qt.name}.gguf")
        ref = build(path, arch, c, qt, tied)
        want = reference_logits(ref, ids, c)
        for dtype, tol in (("float32", 2e-3), ("bf16", 3e-2), ("int8", 5e-2)):
            m = GGUFModel.from_file(path, weight_dtype=dtype, max_seq_len=64,
                                    load_tokenizer=False, verbose=False, shard=(dtype == "bf16"))
            got = m.logits(ids)
            err = np.abs(got - want).max() / np.abs(want).max()
            top1 = (got.argmax(-1) == want.argmax(-1)).mean()
            ok = err < tol if tol else top1 == 1.0
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {arch:6s} {qt.name:5s} tied={tied!s:5s} "
                  f"{dtype:7s} rel_err={err:.2e} top1_match={top1:.0%}"
                  f"{'  [2-device sharded]' if m.mesh is not None else ''}")

        # Incremental decoding (KV cache) must match a full forward pass.
        m = GGUFModel.from_file(path, weight_dtype="float32", max_seq_len=64,
                                load_tokenizer=False, verbose=False)
        greedy = list(m.stream(ids[:4], max_new_tokens=6, temperature=0.0, stop_ids=[]))
        seq = ids[:4]
        for _ in range(6):
            seq = seq + [int(reference_logits(ref, seq, c)[-1].argmax())]
        ok = greedy == seq[4:]
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {arch:6s} {qt.name:5s} KV-cache greedy decode "
              f"{greedy} vs ref {seq[4:]}")
    print("\nALL PASSED" if failures == 0 else f"\n{failures} FAILURE(S)")
    return failures


if __name__ == "__main__":
    sys.exit(1 if run() else 0)

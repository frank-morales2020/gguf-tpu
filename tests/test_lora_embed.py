"""LoRA adapters and per-token embeddings, checked against llama.cpp itself.

Builds tiny models (qwen35 hybrid and llama), writes a llama.cpp-format LoRA adapter
(including token_embd / output and per-layer rank differences), and compares:
  * logits with the adapter        vs  Llama(..., lora_path=adapter)
  * per-token embeddings           vs  Llama(..., embedding=True, pooling_type=NONE)
  * set_lora(None) restores the base model exactly

Run:  python tests/test_lora_embed.py
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gguf  # noqa: E402
from test_vs_llamacpp import D, V, load_vocab, zoo_llama, zoo_qwen35  # noqa: E402

IDS = [1, 450, 7483, 310, 3444, 338, 263, 2217, 5094, 29889, 13, 4013, 338, 263, 1243, 29871]


def write_adapter(base_builder, path, alpha=8.0, seed=1):
    """LoRA on every 2-D matmul weight of the base model + token_embd + output."""
    rng = np.random.default_rng(seed)
    W = gguf.GGUFWriter(path, base_builder.arch)
    W.add_string("general.type", "adapter")
    W.add_string("adapter.type", "lora")
    W.add_float32("adapter.lora.alpha", alpha)
    n = 0
    for name, w in base_builder.tensors.items():
        if w.ndim != 2 or "norm" in name or "ssm_conv1d" in name:
            continue
        r = 4 if "blk.0." in name else 8          # different ranks across layers
        if name == "token_embd.weight":           # a: (vocab, r), b: (n_embd, r)
            a = rng.standard_normal((w.shape[0], r)) * 0.2
            b = rng.standard_normal((w.shape[1], r)) * 0.2
        else:                                     # a: (r, in), b: (out, r)
            a = rng.standard_normal((r, w.shape[1])) * (0.5 / np.sqrt(w.shape[1]))
            b = rng.standard_normal((w.shape[0], r)) * 0.2
        W.add_tensor(name + ".lora_a", a.astype(np.float32))
        W.add_tensor(name + ".lora_b", b.astype(np.float32))
        n += 1
    W.write_header_to_file(); W.write_kv_data_to_file(); W.write_tensors_to_file(); W.close()
    return n


def cos_min(a, b):
    return min(float((x @ y) / np.linalg.norm(x) / np.linalg.norm(y)) for x, y in zip(a, b))


def run():
    import llama_cpp
    from llama_cpp import Llama

    from gguf_tpu import GGUFModel
    llama_cpp.llama_cpp.llama_max_parallel_sequences = lambda: 1   # avoid big recurrent buffers
    vocab = load_vocab()
    tmp = tempfile.mkdtemp()
    fails = 0
    for name, zoo in (("qwen35", zoo_qwen35), ("llama", zoo_llama)):
        b = zoo()
        mpath, apath = os.path.join(tmp, f"{name}.gguf"), os.path.join(tmp, f"{name}-lora.gguf")
        b.write(mpath, vocab)
        n_ad = write_adapter(b, apath)

        # --- reference: llama.cpp with the adapter (logits) and embeddings with/without it
        ref = Llama(model_path=mpath, lora_path=apath, n_ctx=64, logits_all=True, verbose=False)
        ref.eval(IDS)
        want_lora = np.array(ref.scores[:len(IDS)], np.float64)
        ref.close()
        ref = Llama(model_path=mpath, n_ctx=64, logits_all=True, verbose=False)
        ref.eval(IDS)
        want_base = np.array(ref.scores[:len(IDS)], np.float64)
        ref.close()
        text = "The quick brown fox jumps over the lazy dog"
        emb = {}
        for tag, lp in (("base", None), ("lora", apath)):
            e = Llama(model_path=mpath, lora_path=lp, embedding=True, n_ctx=64, n_batch=64,
                      n_ubatch=64, pooling_type=llama_cpp.LLAMA_POOLING_TYPE_NONE, verbose=False)
            ids = e.tokenize(text.encode("utf-8"))
            emb[tag] = (ids, np.array(e.embed(text), np.float64))
            e.close()

        for dtype, tol in (("float32", 0.99999), ("bf16", 0.999), ("int8", 0.998)):
            m = GGUFModel.from_file(mpath, weight_dtype=dtype, max_seq_len=64, load_tokenizer=False,
                                    verbose=False, shard=False, lora=apath)
            c1 = cos_min(m.logits(IDS), want_lora)
            ids, e_want = emb["lora"]
            c2 = cos_min(m.embeddings(ids), e_want)
            if dtype == "float32":
                gen = list(m.stream(IDS[:5], 8, temperature=0.0, stop_ids=[]))
            m.set_lora(None)
            c3 = cos_min(m.logits(IDS), want_base)
            ids, e_want = emb["base"]
            c4 = cos_min(m.embeddings(ids), e_want)
            ok = min(c1, c2, c3, c4) >= tol
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name:7s} {dtype:7s} lora_logits={c1:.6f} "
                  f"lora_embd={c2:.6f} base_logits={c3:.6f} base_embd={c4:.6f}  ({n_ad} adapted tensors)",
                  flush=True)
            if dtype == "float32":           # greedy with adapter, padded prefill
                r = Llama(model_path=mpath, lora_path=apath, n_ctx=64, logits_all=True, verbose=False)
                r.eval(IDS[:5]); rg = []
                for _ in range(8):
                    t = int(np.argmax(r.scores[r.n_tokens - 1])); rg.append(t); r.eval([t])
                r.close()
                gok = gen == rg
                fails += not gok
                print(f"{'PASS' if gok else 'FAIL'}  {name:7s} float32 greedy with adapter "
                      f"{'same' if gok else f'DIFF {gen} vs {rg}'}", flush=True)
    print("\nALL PASSED" if not fails else f"\n{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    sys.exit(1 if run() else 0)

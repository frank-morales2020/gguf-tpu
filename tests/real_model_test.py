"""Test gguf_tpu on real GGUF models, checked against llama.cpp itself.

For every model it:
  1. downloads it (Hugging Face repo id) or uses a local path,
  2. checks the architecture is supported (skips cleanly if not),
  3. picks bf16 or int8 so the weights fit in TPU memory,
  4. compares the TPU logits with llama.cpp on CPU on the same token ids
     (cosine similarity and top-1 agreement at every position),
  5. compares tokenizers, greedy generations and measures tokens/s.

Colab TPU usage:
  !pip install -q gguf transformers sentencepiece huggingface_hub llama-cpp-python
  %run tests/real_model_test.py         # %run, not !python: only one process may hold the TPU --hf-user YOUR_HF_NAME \
        qwen2.5-0.5b-topo-governed-cbp-fineweb-GGUF \
        TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks-GGUF \
        mistral-7b-text-to-sql-topo-Q8_0-GGUF
  # or local files:  !python tests/real_model_test.py /content/drive/MyDrive/models/x.gguf
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import gguf  # noqa: E402
import jax  # noqa: E402

from gguf_tpu import SUPPORTED_ARCHS, GGUFModel  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Translate to SQL: show the names of all employees hired after 2020.",
]
# frankmorales2020 registry models that gguf_tpu supports and that fit one 16 GB TPU chip
# (weight format is picked automatically: bf16 -> int8 -> int4). Smallest first.
DEFAULT_MODELS = [
    "qwen2.5-0.5b-topo-governed-cbp-fineweb-GGUF",              # qwen2      0.49B
    "TOPO2026-gov_mask_tf5-taskfree-Qwen2.5-0.5B-13tasks-GGUF",  # qwen2      0.63B
    "voxtral-mini-4b-realtime-2602-topo-triton-GGUF",           # mistral3   3.4B (text decoder)
    "mistral-7b-text-to-sql-topo-Q8_0-GGUF",                    # llama      7.2B
    "gemma-4-e4b-unesco-optimized-GGUF",                        # gemma4     7.5B
    "nemotron-3.5-bolt-e4b-topo-governed-fineweb-gguf",         # gemma4     7.5B
    "certified-scorpion-topo-cbp-qwen-master-GGUF",             # qwen2      7.6B
    "Kimi-VL-A3B-Instruct-alpaca-ft-GGUF",                      # deepseek2  16B MoE (text)
    "deepseek-moe-16b-topo-cbp-merged-gguf",                    # deepseek   16.4B MoE
    "gpt-oss-20b-topo-governed-cbp-new-version2-gguf",          # gpt-oss    20.9B MoE
]
# Also supported, but need a multi-chip TPU (v5e-8 / v6e-8 ...) or are borderline on one chip:
#   Gemma-4-26B-A4B-alpaca-topo-epoch-1-Q8_0-GGUF (gemma4 25B), GLM-4-32B-0414-topo-triton-Q8_0-GGUF
#   (glm4), sarvam-30b-topo-governed-gguf (bailingmoe2), llama-3.1-70b / deepseek-r1-distill-llama-70b
#   (llama), mixtral-8x22b-instruct (llama MoE, 141B)
QUANT_PREFERENCE = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_0", "BF16", "F16"]


# ------------------------------------------------------------------ helpers
def get_hf_token(cli_token: str | None) -> str | None:
    """--token, else $HF_TOKEN, else Colab Secrets (userdata 'HF_TOKEN')."""
    if cli_token:
        return cli_token
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def resolve(spec: str, hf_user: str | None, cache_dir: str, token: str | None = None) -> str:
    """Local .gguf path, 'user/repo', 'repo' (+ --hf-user), or 'user/repo:file.gguf'."""
    if os.path.isfile(spec):
        return spec
    from huggingface_hub import hf_hub_download, list_repo_files
    filename = None
    if ":" in spec:
        spec, filename = spec.split(":", 1)
    repo = spec if "/" in spec else f"{hf_user}/{spec}"
    if "/" not in spec and not hf_user:
        raise ValueError(f"'{spec}' needs --hf-user (or give 'user/{spec}')")
    if filename is None:
        files = [f for f in list_repo_files(repo, token=token) if f.endswith(".gguf")
                 and "mmproj" not in f.lower() and not re.search(r"-0000[2-9]-of-", f)]
        if not files:
            raise FileNotFoundError(f"no .gguf files in {repo}")

        def rank(f):
            for i, q in enumerate(QUANT_PREFERENCE):
                if q.lower() in f.lower():
                    return i
            return len(QUANT_PREFERENCE)
        filename = sorted(files, key=rank)[0]
        if re.search(r"-00001-of-", filename):
            raise NotImplementedError(f"{filename} is a split GGUF; merge it with llama-gguf-split first")
    print(f"  downloading {repo}/{filename} ...", flush=True)
    return hf_hub_download(repo, filename, cache_dir=cache_dir, token=token)


def inspect_file(path: str):
    r = gguf.GGUFReader(path)
    f = r.get_field("general.architecture")
    arch = bytes(f.parts[f.data[0]]).decode()
    n_params = sum(int(t.n_elements) for t in r.tensors)
    types = sorted({t.tensor_type.name for t in r.tensors})
    return arch, n_params, types


def device_memory_bytes() -> int | None:
    try:
        stats = jax.devices()[0].memory_stats() or {}
        per = stats.get("bytes_limit")
        return per * len(jax.devices()) if per else None
    except Exception:
        return None


def pick_dtype(path: str, forced: str | None):
    if forced:
        return forced
    from gguf_tpu import pick_weight_dtype
    return pick_weight_dtype(path)


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ------------------------------------------------------- llama.cpp reference
class LlamaCppRef:
    def __init__(self, path, n_ctx):
        from llama_cpp import Llama
        self.llm = Llama(model_path=path, n_ctx=n_ctx, logits_all=True, n_gpu_layers=0,
                         n_threads=os.cpu_count(), verbose=False)

    def tokenize(self, text):
        return self.llm.tokenize(text.encode("utf-8"), add_bos=True, special=True)

    def logits(self, ids):
        self.llm.reset()
        self.llm.eval(ids)
        return np.array(self.llm.scores[: len(ids)], dtype=np.float32)

    def greedy(self, ids, n):
        self.llm.reset()
        self.llm.eval(ids)
        out = []
        for _ in range(n):
            tok = int(np.argmax(self.llm.scores[self.llm.n_tokens - 1]))
            out.append(tok)
            if tok == self.llm.token_eos():
                break
            self.llm.eval([tok])
        return out

    def close(self):
        self.llm.close() if hasattr(self.llm, "close") else None
        del self.llm


# --------------------------------------------------------------------- main
def test_one(spec, args):
    row = {"model": spec.split("/")[-1][:48], "status": "?", "notes": ""}
    try:
        path = resolve(spec, args.hf_user, args.cache_dir, args.token)
        arch, n_params, types = inspect_file(path)
        row.update(arch=arch, params=f"{n_params / 1e9:.2f}B", quant="/".join(types[-2:]))
        if arch not in SUPPORTED_ARCHS:
            row.update(status="SKIP", notes=f"arch '{arch}' not supported yet")
            return row
        dtype = pick_dtype(path, args.dtype)
        mem = device_memory_bytes()
        if mem and n_params * 0.55 > mem * 0.9:
            row.update(status="SKIP", notes="too large for this TPU's memory even in int4")
            return row
        row["dtype"] = dtype

        t0 = time.time()
        m = GGUFModel.from_file(path, weight_dtype=dtype, max_seq_len=args.ctx, verbose=False)
        row["load_s"] = f"{time.time() - t0:.0f}"

        ref = None
        if not args.no_ref:
            try:
                ref = LlamaCppRef(path, n_ctx=args.ctx)
            except ImportError:
                row["notes"] += "no llama-cpp-python: logits not cross-checked; "

        cos_all, top1_all, tok_match, gen_match = [], [], [], []
        for prompt in PROMPTS:
            ids = ref.tokenize(prompt) if ref else m.encode(prompt)
            if ref and m.tokenizer is not None:
                ours = m.encode(prompt)
                tok_match.append(ours == ids)
            got = m.logits(ids)
            if ref:
                want = ref.logits(ids)
                cos_all += [cosine(got[i], want[i]) for i in range(len(ids))]
                top1_all.append(float((got.argmax(-1) == want.argmax(-1)).mean()))
                g_ours = list(m.stream(ids, args.gen, temperature=0.0))
                g_ref = ref.greedy(ids, args.gen)
                k = next((i for i, (a, b) in enumerate(zip(g_ours, g_ref)) if a != b),
                         min(len(g_ours), len(g_ref)))
                gen_match.append(f"{k}/{min(len(g_ours), len(g_ref))}")

        # speed (after compile)
        ids = m.encode(PROMPTS[0]) if m.tokenizer is not None else [1, 2, 3, 4]
        list(m.stream(ids, 8, temperature=0.0, stop_ids=[]))
        t0 = time.time()
        n = len(list(m.stream(ids, args.speed_tokens, temperature=0.0, stop_ids=[])))
        row["tok_s"] = f"{n / (time.time() - t0):.1f}"

        sample = m.generate(PROMPTS[0], 24, temperature=0.0) if m.tokenizer is not None else ""
        row["sample"] = repr(sample)[:70]

        if ref:
            row["cos_min"] = f"{min(cos_all):.4f}"
            row["cos_mean"] = f"{np.mean(cos_all):.4f}"
            row["top1"] = f"{np.mean(top1_all):.0%}"
            row["greedy_same"] = ",".join(gen_match)
            row["tokenizer"] = "same" if all(tok_match) else (
                "DIFF" if tok_match else "n/a")
            need = {"bf16": 0.995, "int8": 0.99, "int4": 0.97}.get(dtype, 0.99)
            ok = np.mean(cos_all) > need and np.mean(top1_all) >= (0.9 if dtype != "int4" else 0.8)
            row["status"] = "PASS" if ok else "FAIL"
            ref.close()
        else:
            row["status"] = "RAN"
        del m
        gc.collect()
    except Exception as e:
        row.update(status="ERROR", notes=f"{type(e).__name__}: {e}"[:200])
        if args.verbose:
            traceback.print_exc()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="local .gguf paths or Hugging Face repo ids "
                    "(default: the supported models in --hf-user's registry)")
    ap.add_argument("--hf-user", default="frankmorales2020",
                    help="Hugging Face user/org for bare repo names")
    ap.add_argument("--token", default=None,
                    help="HF token (default: $HF_TOKEN or Colab Secrets 'HF_TOKEN')")
    ap.add_argument("--dtype", choices=["bf16", "int8", "int4", "float32"], help="force weight dtype")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--gen", type=int, default=16, help="greedy tokens to compare")
    ap.add_argument("--speed-tokens", type=int, default=64)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-ref", action="store_true", help="skip llama.cpp comparison")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    args.token = get_hf_token(args.token)
    if not args.models:
        args.models = DEFAULT_MODELS

    print(f"HF token: {'found' if args.token else 'none (public repos only)'}")
    print(f"JAX {jax.__version__} on {jax.devices()}  "
          f"(device memory total: {(device_memory_bytes() or 0) / 1e9:.1f} GB)\n")
    rows = []
    for spec in args.models:
        print(f"=== {spec}", flush=True)
        row = test_one(spec, args)
        rows.append(row)
        for k, v in row.items():
            if k != "model":
                print(f"  {k:12s} {v}")
        print(flush=True)

    print("SUMMARY")
    for r in rows:
        print(f"  {r['status']:5s}  {r['model']:48s} {r.get('arch', ''):8s} "
              f"{r.get('dtype', ''):5s} cos={r.get('cos_mean', '-'):7s} top1={r.get('top1', '-'):5s} "
              f"tok/s={r.get('tok_s', '-'):6s} {r.get('notes', '')}")
    failed = any(r["status"] in ("FAIL", "ERROR") for r in rows)
    try:                      # under %run in a notebook: don't raise SystemExit
        get_ipython  # noqa: F821
        return rows
    except NameError:
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

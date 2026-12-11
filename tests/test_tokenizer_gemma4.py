"""gguf-tpu's native Gemma 4 tokenizer, checked against llama.cpp.

1. llama.cpp's own Gemma 4 tokenizer test cases (models/ggml-vocab-gemma-4.gguf.inp/.out).
2. The same vocab vs llama-cpp-python on 300 random texts (spaces, newlines, digits,
   punctuation, accents, CJK, emoji).
3. CellGemma-style vocabulary: gene names appended as USER_DEFINED tokens. Every gene must
   come out as one token, and gguf-tpu must match llama.cpp on 500 random gene lists.

The vocab (15 MB, MIT, from llama.cpp) is taken from $GGUF_TPU_GEMMA4_VOCAB, a local
llama.cpp checkout, or downloaded once into ~/.cache/gguf-tpu.

Run:  python tests/test_tokenizer_gemma4.py
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import gguf  # noqa: E402

from gguf_tpu.tokenizer import _read_metadata, load_tokenizer  # noqa: E402

NAME = "ggml-vocab-gemma-4.gguf"
URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/"
GENES = ["XBP1", "HSPA5", "ATF4", "DDIT3", "ERN1", "EIF2AK3", "ATF6", "ATF6B", "SEL1L", "HYOU1",
         "DNAJB9", "TP53", "MYC", "GAPDH", "ACTB", "SPI1", "CEBPA", "GATA1", "HSPA5-AS1", "MT-ND1",
         "KLF1", "IRF8", "CD34", "PTPRC", "EIF2S1", "PERK", "NFE2L2", "C1orf43", "LINC00476", "RPL13A"]


def vocab_file(name):
    cands = [os.environ.get("GGUF_TPU_GEMMA4_VOCAB", "") if name == NAME else "",
             os.path.join(os.path.dirname(__file__), "data", name),
             os.path.expanduser(f"~/llama.cpp/models/{name}"),
             f"/home/claude/llama.cpp/models/{name}", f"/content/llama.cpp/models/{name}"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    cache = os.path.expanduser(f"~/.cache/gguf-tpu/{name}")
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        urllib.request.urlretrieve(URL + name, cache)
    return cache


def write_gene_vocab(src, dst, genes):
    """Copy the Gemma 4 vocab GGUF and append `genes` as USER_DEFINED tokens."""
    rd = gguf.GGUFReader(src)
    meta = _read_metadata(src)
    w = gguf.GGUFWriter(dst, meta["general.architecture"])
    skip = {"general.architecture", "tokenizer.ggml.tokens", "tokenizer.ggml.scores",
            "tokenizer.ggml.token_type"}
    for key, f in rd.fields.items():
        if key.startswith("GGUF.") or key in skip:
            continue
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(key, meta[key], f.types[0], sub_type=sub)
    w.add_token_list(meta["tokenizer.ggml.tokens"] + genes)
    w.add_token_scores(meta["tokenizer.ggml.scores"] + [-1000.0] * len(genes))
    w.add_token_types(meta["tokenizer.ggml.token_type"] + [int(gguf.TokenType.USER_DEFINED)] * len(genes))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return len(meta["tokenizer.ggml.tokens"])


def random_text(rng):
    pieces = ["the", " cell", " The", "  ", "\n", "\n\n", "\t", "123", "4567", " 9", ",", ".", "!?",
              "'s", " don't", "été", " Ünïcödé", " 你好", "世界", " 🦙", "🔥🔥", " ->", " --", "(x)",
              "  spaces", "\n  indented", " CAPS", "mixedCase", " über", " naïve", "\r\n", " ...", "#", "@"]
    return "".join(rng.choice(pieces) for _ in range(rng.randint(1, 25)))


def main():
    import llama_cpp
    llama_cpp.llama_log_set(_q := llama_cpp.llama_log_callback(lambda *a: None), None)
    fails = 0
    src = vocab_file(NAME)
    tok = load_tokenizer(src)

    # 1) llama.cpp's own test cases
    inp = open(vocab_file(NAME + ".inp"), encoding="utf-8").read().split("\n__ggml_vocab_test__\n")
    out = open(vocab_file(NAME + ".out"), encoding="utf-8").read().split("\n")
    n = min(len(inp), len(out))
    ok = sum(tok.encode(s) == [int(x) for x in o.split()] for s, o in zip(inp[:n], out[:n]))
    fails += ok != n
    print(f"{'PASS' if ok == n else 'FAIL'} llama.cpp gemma-4 test file: {ok}/{n}")

    # 2) random texts vs llama-cpp-python
    v = llama_cpp.Llama(model_path=src, vocab_only=True, verbose=False)
    rng = random.Random(0)
    texts = [random_text(rng) for _ in range(300)]
    bad = [s for s in texts if tok.encode(s) != v.tokenize(s.encode(), add_bos=False, special=False)]
    fails += bool(bad)
    print(f"{'PASS' if not bad else 'FAIL'} random texts vs llama.cpp: {len(texts) - len(bad)}/{len(texts)}"
          + (f"  first diff: {bad[0]!r}" if bad else ""))
    del v

    # 3) CellGemma-style gene vocabulary (USER_DEFINED tokens)
    dst = os.path.join(tempfile.mkdtemp(), "gemma4-genes.gguf")
    base = write_gene_vocab(src, dst, GENES)
    gtok = load_tokenizer(dst)
    v = llama_cpp.Llama(model_path=dst, vocab_only=True, verbose=False)
    whole = all(gtok.encode(g) == [base + i] for i, g in enumerate(GENES))
    texts = [" ".join(rng.choice("+-") + rng.choice(GENES) for _ in range(rng.randint(5, 40)))
             for _ in range(500)]
    texts += ["Knockdown of XBP1 and ATF6B, then HSPA5-AS1 rose.", "MYC\nGAPDH\n\nTP53", "ATF6BXBP1"]
    bad = [s for s in texts if gtok.encode(s) != v.tokenize(s.encode(), add_bos=False, special=False)]
    ok3 = whole and not bad
    fails += not ok3
    print(f"{'PASS' if ok3 else 'FAIL'} gene tokens: each gene one token: {whole};  "
          f"vs llama.cpp {len(texts) - len(bad)}/{len(texts)}" + (f"  first diff: {bad[0]!r}" if bad else ""))
    print("decode:", repr(gtok.decode(gtok.encode("+XBP1 -HSPA5 the cell"))))

    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

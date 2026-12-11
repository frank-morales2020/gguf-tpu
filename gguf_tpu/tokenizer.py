"""Tokenizer built from the vocab embedded in the GGUF file (no download needed).

Strategy:
  1. Official route: transformers.AutoTokenizer(..., gguf_file=...). Recent
     transformers versions need PyTorch installed for this.
  2. Torch-free route: read the metadata with gguf-py ourselves and hand it to
     transformers' GGUF->fast-tokenizer converter. Lets TPU VMs skip PyTorch.
"""
from __future__ import annotations

import os

import gguf


def _read_metadata(path: str) -> dict:
    reader = gguf.GGUFReader(path)
    meta = {}
    for name, f in reader.fields.items():
        if not f.types:
            continue
        kind = f.types[0]
        if kind == gguf.GGUFValueType.ARRAY:
            sub = f.types[-1] if len(f.types) > 1 else None
            if sub == gguf.GGUFValueType.STRING:
                meta[name] = [bytes(f.parts[i]).decode("utf-8", errors="replace") for i in f.data]
            else:
                meta[name] = [f.parts[i].tolist()[0] for i in f.data]
        elif kind == gguf.GGUFValueType.STRING:
            meta[name] = bytes(f.parts[f.data[0]]).decode("utf-8")
        else:
            meta[name] = f.parts[f.data[0]].tolist()[0]
    return meta


def _torch_free(path: str):
    from transformers import PreTrainedTokenizerFast
    from transformers.integrations.gguf import gguf_tokenizer_mapping as m

    meta = _read_metadata(path)
    groups = {
        group: {new: meta[f"tokenizer.{old}"] for old, new in renames.items()
                if f"tokenizer.{old}" in meta}
        for group, renames in m.GGUF_TOKENIZER_MAPPING.items()
    }
    tok_dict, tok_cfg = groups["tokenizer"], groups["tokenizer_config"]
    if tok_dict.get("tokenizer_type") == "llama":
        tok_cfg.setdefault("add_bos_token", True)
    for name, key in m._SPECIAL_TOKENS.items():
        tid = meta.get(f"tokenizer.ggml.{key}")
        tok_cfg[name] = tok_dict["tokens"][tid] if tid is not None else None
    backend, extra = m.convert_gguf_tokenizer(meta["general.architecture"], tok_dict)
    tok_cfg = {k: v for k, v in tok_cfg.items() if v is not None}
    return PreTrainedTokenizerFast(tokenizer_object=backend, **tok_cfg, **extra)


# Split patterns for pre-tokenizer styles llama.cpp knows but the HF GGUF converter does not.
# Kimi-K2: from Kimi's tokenization_kimi.py, as documented in llama.cpp's unicode.cpp.
EXTRA_SPLITS = {
    "kimi-k2": (
        r"[\p{Han}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    # DeepSeek: several splits applied in sequence (copied from llama.cpp llama-vocab.cpp)
    "deepseek-llm": ['[\r\n]', '\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+', '\\s?[!-/:-~！-／：-～‘-‟\u3000-。]+', '\\s+$', '[一-龥ࠀ-一가-\ud7ff]+', '\\p{N}+'],
    "deepseek-coder": ['[\r\n]', '\\s?\\p{L}+', '\\s?\\p{P}+', '[一-龥ࠀ-一가-\ud7ff]+', '\\p{N}'],
}
# llama.cpp uses a whole word from the vocab before applying merges for these styles
IGNORE_MERGES = {"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0",
                 "jina-v5-nano", "lfm2", "glm4", "glm5"}


def _match_llama_cpp(tok, gguf_path: str):
    """Align edge-case behaviour with llama.cpp's tokenizer.

    SentencePiece ('llama') vocabs: llama.cpp adds the '▁' space prefix to every
    text fragment at the start or after a special token ("always"), while the HF
    converter uses "first", which skips it when the text already starts with a
    space (" Hello" -> llama.cpp: ['▁', '▁Hello'], HF: ['▁Hello']).
    """
    meta = _read_metadata(gguf_path)
    pre = meta.get("tokenizer.ggml.pre")
    if meta.get("tokenizer.ggml.model") == "gpt2":
        if pre in IGNORE_MERGES:
            try:
                tok.backend_tokenizer.model.ignore_merges = True
            except Exception:
                pass
        if pre in EXTRA_SPLITS:
            from tokenizers import Regex, pre_tokenizers
            pats = EXTRA_SPLITS[pre]
            pats = [pats] if isinstance(pats, str) else pats
            tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                [pre_tokenizers.Split(Regex(x), behavior="isolated") for x in pats]
                + [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        return tok
    if meta.get("tokenizer.ggml.model") != "llama":
        return tok
    # The Metaspace pre-tokenizer never prepends when text already starts with '▁',
    # even with prepend_scheme="always", so do it in the normalizer, which runs once
    # per text fragment between special tokens - exactly like llama.cpp.
    from tokenizers import normalizers, pre_tokenizers
    backend = tok.backend_tokenizer
    steps = [normalizers.Prepend("▁")] if meta.get("tokenizer.ggml.add_space_prefix", True) else []
    backend.normalizer = normalizers.Sequence(steps + [normalizers.Replace(" ", "▁")])
    backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never",
                                                     split=False)
    return tok


def load_tokenizer(gguf_path: str):
    tok = _load_tokenizer(gguf_path)
    try:
        return _match_llama_cpp(tok, gguf_path)
    except Exception:          # never fail loading over an edge-case fix
        return tok


def _load_tokenizer(gguf_path: str):
    try:
        import transformers  # noqa: F401
    except ImportError as e:
        raise ImportError("Text prompts need `pip install transformers`. "
                          "Or pass token ids directly.") from e
    errors = []
    try:
        import torch  # noqa: F401
        from transformers import AutoTokenizer
        d, f = os.path.split(os.path.abspath(gguf_path))
        return AutoTokenizer.from_pretrained(d, gguf_file=f)
    except Exception as e:  # torch missing, or transformers changed - try the next route
        errors.append(f"AutoTokenizer: {type(e).__name__}: {e}")
    try:
        return _torch_free(gguf_path)
    except Exception as e:
        errors.append(f"torch-free converter: {type(e).__name__}: {e}")
    raise RuntimeError("Could not build a tokenizer from the GGUF file:\n  " + "\n  ".join(errors))

"""Tokenizer built from the vocab embedded in the GGUF file (no download needed).

Strategy:
  * Gemma 4 vocabularies (tokenizer.ggml.model == "gemma4"): built natively with the
    `tokenizers` library from the GGUF's own vocab and merges, mirroring llama.cpp's
    gemma4 tokenizer. No transformers needed.
  * Everything else:
    1. Official route: transformers.AutoTokenizer(..., gguf_file=...). Recent
       transformers versions need PyTorch installed for this.
    2. Torch-free route: read the metadata with gguf-py ourselves and hand it to
       transformers' GGUF->fast-tokenizer converter. Lets TPU VMs skip PyTorch.
  * In all cases, USER_DEFINED tokens (e.g. CellGemma's gene names) are matched whole
    before BPE, like llama.cpp does.
"""
from __future__ import annotations

import os

import gguf


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}


def _read_metadata_fast(path: str) -> dict:
    """Parse only the GGUF key/value header. gguf.GGUFReader builds a numpy view per
    array element, which takes ~25 s for a 262k-token vocab with 515k merges."""
    import mmap
    import struct
    with open(path, "rb") as fh:
        buf = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if buf[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        version, = struct.unpack_from("<I", buf, 4)
        if version < 2:
            raise ValueError("GGUF v1 not supported by the fast reader")
        n_kv, = struct.unpack_from("<Q", buf, 16)
        off = 24
        u64 = struct.Struct("<Q").unpack_from
        u32 = struct.Struct("<I").unpack_from

        def string(o):
            n, = u64(buf, o)
            return buf[o + 8:o + 8 + n].decode("utf-8", errors="replace"), o + 8 + n

        def value(t, o):
            if t == 8:
                return string(o)
            if t == 9:
                sub, = u32(buf, o)
                n, = u64(buf, o + 4)
                o += 12
                if sub == 8:
                    out = []
                    for _ in range(n):
                        k, = u64(buf, o)
                        out.append(buf[o + 8:o + 8 + k].decode("utf-8", errors="replace"))
                        o += 8 + k
                    return out, o
                if sub in _SCALAR:
                    st = struct.Struct(_SCALAR[sub])
                    vals = [v[0] for v in st.iter_unpack(buf[o:o + n * st.size])]
                    if sub == 7:
                        vals = [bool(v) for v in vals]
                    return vals, o + n * st.size
                out = []
                for _ in range(n):
                    v, o = value(sub, o)
                    out.append(v)
                return out, o
            st = struct.Struct(_SCALAR[t])
            return st.unpack_from(buf, o)[0], o + st.size

        n_tensors, = struct.unpack_from("<Q", buf, 8)
        meta = {"GGUF.version": version, "GGUF.tensor_count": n_tensors, "GGUF.kv_count": n_kv}
        for _ in range(n_kv):
            key, off = string(off)
            t, = u32(buf, off)
            v, off = value(t, off + 4)
            meta[key] = v
        return meta
    finally:
        buf.close()


def _read_metadata(path: str) -> dict:
    try:
        return _read_metadata_fast(path)
    except Exception:
        return _read_metadata_slow(path)


def _read_metadata_slow(path: str) -> dict:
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
    # Qwen3.5: llama.cpp's rewrite of tokenizer.json's regex (explicit case classes instead of (?i:))
    "qwen35": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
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


TOKEN_CONTROL, TOKEN_USER_DEFINED = 3, 4


class GGUFTokenizer:
    """Small tokenizer object with the methods gguf-tpu uses (encode / decode /
    apply_chat_template), backed by a `tokenizers.Tokenizer`."""

    def __init__(self, backend, meta: dict):
        self.backend_tokenizer = backend
        toks = meta["tokenizer.ggml.tokens"]
        self.chat_template = meta.get("tokenizer.chat_template")
        bos, eos = meta.get("tokenizer.ggml.bos_token_id"), meta.get("tokenizer.ggml.eos_token_id")
        self.bos_token = toks[bos] if bos is not None else None
        self.eos_token = toks[eos] if eos is not None else None
        self.bos_token_id, self.eos_token_id = bos, eos

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = self.backend_tokenizer.encode(text, add_special_tokens=False).ids
        if add_special_tokens and self.bos_token_id is not None:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self.backend_tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, tokenize: bool = False,
                            add_generation_prompt: bool = True, **kw):
        if not self.chat_template:
            raise ValueError("this GGUF has no chat template")
        import jinja2

        def _raise(msg):
            raise jinja2.exceptions.TemplateError(msg)
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                                 extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = _raise
        text = env.from_string(self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token or "", eos_token=self.eos_token or "", **kw)
        return self.encode(text) if tokenize else text


def _split_merge(m: str, vocab: dict) -> tuple[str, str]:
    """GGUF stores merges as 'left right'; tokens may themselves contain spaces."""
    i = m.find(" ")
    while i != -1:
        a, b = m[:i], m[i + 1:]
        if a in vocab and b in vocab:
            return a, b
        i = m.find(" ", i + 1)
    a, _, b = m.partition(" ")
    return a, b


def _gemma4_native(meta: dict) -> GGUFTokenizer:
    """llama.cpp's gemma4 tokenizer: spaces -> '▁', split off runs of newlines, BPE on
    raw UTF-8 with byte fallback (<0xXX> tokens); no space prefix."""
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
    toks = meta["tokenizer.ggml.tokens"]
    vocab = {}
    for i, t in enumerate(toks):
        vocab.setdefault(t, i)
    merges = [_split_merge(m, vocab) for m in meta["tokenizer.ggml.merges"]]
    unk = meta.get("tokenizer.ggml.unknown_token_id")
    bpe = models.BPE(vocab=vocab, merges=merges, byte_fallback=True, fuse_unk=False,
                     unk_token=toks[unk] if unk is not None else None)
    tk = Tokenizer(bpe)
    tk.normalizer = normalizers.Replace(" ", "▁")
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"\n+"), behavior="isolated")
    tk.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(),
                                    decoders.Fuse()])
    return GGUFTokenizer(tk, meta)


def _add_user_defined(tok, meta: dict) -> None:
    """Register CONTROL (special) and USER_DEFINED tokens as added tokens, matched whole
    in the raw text before BPE - llama.cpp's tokenizer_st_partition."""
    from tokenizers import AddedToken
    types = meta.get("tokenizer.ggml.token_type")
    if not types:
        return
    toks = meta["tokenizer.ggml.tokens"]
    backend = tok.backend_tokenizer
    have = set(backend.get_added_tokens_decoder()) if hasattr(backend, "get_added_tokens_decoder") else set()
    special = [AddedToken(toks[i], special=True, normalized=False)
               for i, t in enumerate(types) if t == TOKEN_CONTROL and i not in have]
    user = [AddedToken(toks[i], special=False, normalized=False)
            for i, t in enumerate(types) if t == TOKEN_USER_DEFINED and i not in have]
    if special:
        backend.add_special_tokens(special)
    if user:
        backend.add_tokens(user)


def load_tokenizer(gguf_path: str):
    meta = _read_metadata(gguf_path)
    if meta.get("tokenizer.ggml.model") == "gemma4":
        tok = _gemma4_native(meta)
        _add_user_defined(tok, meta)
        return tok
    tok = _load_tokenizer(gguf_path)
    try:
        tok = _match_llama_cpp(tok, gguf_path)
    except Exception:          # never fail loading over an edge-case fix
        pass
    try:
        _add_user_defined(tok, meta)
    except Exception:
        pass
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

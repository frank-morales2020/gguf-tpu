"""High-level API: load a GGUF file onto TPU and generate text."""
from __future__ import annotations

import time
from functools import partial
from typing import Iterator, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .loader import load_gguf
from .model import forward, init_cache
from .sharding import cache_sharding, make_mesh, make_shard_fn
from .spec import ModelSpec


def pick_weight_dtype(path: str, headroom: float = 0.80) -> str:
    """Largest weight format whose size fits in total device memory."""
    import gguf
    ts = gguf.GGUFReader(path).tensors
    n = sum(int(t.n_elements) for t in ts)
    n_exp = sum(int(t.n_elements) for t in ts if t.name.endswith("_exps.weight"))
    total = None
    try:
        stats = jax.devices()[0].memory_stats() or {}
        per = stats.get("bytes_limit") or stats.get("bytes_reservable_limit")
        total = per * len(jax.devices()) if per else None
    except Exception:
        pass
    if not total:
        # unknown device memory (e.g. CPU): bf16 for small models, else play safe
        return "bf16" if n * 2 <= 8e9 else ("int8" if n <= 12e9 else "int4")
    need = {"bf16": 2.0 * n, "int8": 1.0 * n,
            "int4": (0.6 * n_exp + 1.0 * (n - n_exp)) if n_exp else 0.6 * n}
    for name in ("bf16", "int8", "int4"):
        if need[name] <= total * headroom:
            return name
    return "int4"


def _bucket(n: int, minimum: int = 16) -> int:
    b = minimum
    while b < n:
        b *= 2
    return b


def _sample(logits, key, temperature, top_p, top_k: int, use_top_p: bool):
    """logits (B, V) -> token ids (B,). Traced inside the decode step."""
    if temperature is None:                                   # greedy
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)
    l = logits / jnp.maximum(temperature, 1e-6)
    if top_k > 0:
        kth = jax.lax.top_k(l, top_k)[0][..., -1:]
        l = jnp.where(l < kth, -jnp.inf, l)
    if use_top_p:
        sorted_l = jnp.sort(l, axis=-1)[..., ::-1]
        cum = jnp.cumsum(jax.nn.softmax(sorted_l, axis=-1), axis=-1)
        cutoff_idx = jnp.minimum(jnp.sum(cum < top_p, axis=-1, keepdims=True), l.shape[-1] - 1)
        cutoff = jnp.take_along_axis(sorted_l, cutoff_idx, axis=-1)
        l = jnp.where(l < cutoff, -jnp.inf, l)
    return jax.random.categorical(key, l, axis=-1).astype(jnp.int32)


def _to_ids(prompt):
    """Accept text, a list of ids, or a tokenizer output (dict/BatchEncoding)."""
    if hasattr(prompt, "keys") and "input_ids" in prompt:
        prompt = prompt["input_ids"]
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    prompt = list(prompt)
    if prompt and isinstance(prompt[0], (list, tuple)):       # batch of one
        prompt = list(prompt[0])
    return [int(t) for t in prompt]


class GGUFModel:
    def __init__(self, spec: ModelSpec, segments, params, *, max_seq_len: int, mesh=None,
                 tokenizer=None, cache_dtype=jnp.bfloat16):
        self.spec, self.segments, self.params, self.mesh = spec, segments, params, mesh
        self.cfg = spec                      # backwards-compatible alias
        self.max_seq_len = max_seq_len
        self.tokenizer = tokenizer
        self.cache_dtype = cache_dtype
        self._fwd = jax.jit(partial(forward, spec=spec, segments=segments), donate_argnums=(1,))
        self._steps = {}

    def _step_fn(self, greedy: bool, top_k: int, use_top_p: bool):
        """One compiled TPU call per token: forward + sampling + position update."""
        k = (greedy, top_k, use_top_p)
        if k not in self._steps:
            spec, segments = self.spec, self.segments

            def step(params, cache, tok, pos, key, temperature, top_p):
                logits, cache = forward(params, cache, tok[:, None], pos, spec, segments)
                key, sub = jax.random.split(key)
                nxt = _sample(logits[:, -1], sub, None if greedy else temperature, top_p,
                              top_k, use_top_p)
                return nxt, cache, pos + 1, key
            self._steps[k] = jax.jit(step, donate_argnums=(1,))
        return self._steps[k]

    # ------------------------------------------------------------------ load
    @classmethod
    def from_file(cls, path: str, *, weight_dtype: str = "auto", max_seq_len: int = 2048,
                  shard: bool = True, load_tokenizer: bool = True, verbose: bool = True,
                  lora: str | None = None, lora_scale: float = 1.0):
        """Load a .gguf file onto all available accelerators.

        weight_dtype: "bf16" (default), "int8" (1/2 the memory), "int4" (1/4 the memory),
                      or "float32"; "auto" picks the best that fits in device memory.
        shard: split the model across every TPU chip (tensor / expert parallel).
        lora: optional llama.cpp LoRA adapter (.gguf), applied at run time like llama.cpp.
        """
        mesh = make_mesh() if (shard and len(jax.devices()) > 1) else None
        if weight_dtype == "auto":
            weight_dtype = pick_weight_dtype(path)
        spec, segments, params = load_gguf(path, weight_dtype=weight_dtype, verbose=verbose,
                                           shard_fn=make_shard_fn(mesh) if mesh else None)
        max_seq_len = min(max_seq_len, spec.context_length)
        tok = None
        if load_tokenizer:
            try:
                from .tokenizer import load_tokenizer as _lt
                tok = _lt(path)
            except Exception as e:  # tokenizer is optional; ids still work
                if verbose:
                    print(f"[gguf_tpu] tokenizer not loaded ({type(e).__name__}: {e}); "
                          "pass token ids instead of text.")
        if verbose:
            print(f"[gguf_tpu] devices: {jax.devices()}  sharded: {mesh is not None}")
        cache_dtype = jnp.float32 if weight_dtype == "float32" else jnp.bfloat16
        model = cls(spec, segments, params, max_seq_len=max_seq_len, mesh=mesh, tokenizer=tok,
                    cache_dtype=cache_dtype)
        if lora:
            model.set_lora(lora, lora_scale)
        return model

    def set_lora(self, path: str | None, scale: float = 1.0):
        """Apply a llama.cpp LoRA adapter (or None to remove it). The base weights stay
        loaded; only the small adapter matrices change."""
        from .lora import attach_lora
        if not hasattr(self, "_base_params"):
            self._base_params = self.params
        if path is None:
            self.params = self._base_params
        else:
            # adapters stay float32 (llama.cpp keeps them in their file type; they are small)
            self.params = attach_lora(self._base_params, self.spec, self.segments, path, scale,
                                      jnp.float32)
        return self

    # --------------------------------------------------------------- helpers
    def new_cache(self, batch: int = 1):
        cache = init_cache(self.spec, self.segments, batch, self.max_seq_len, self.cache_dtype)
        if self.mesh is not None:
            for c, (a, _) in zip(cache["segments"], self.segments):
                if c is not None and "k" in c:
                    sh = cache_sharding(self.mesh, self.spec, a, c["k"].shape)
                    c["k"], c["v"] = jax.device_put(c["k"], sh), jax.device_put(c["v"], sh)
        return cache

    def logits(self, token_ids: Sequence[int]) -> np.ndarray:
        """Full-sequence logits (T, V) for one prompt - useful for testing/eval."""
        ids = np.asarray(token_ids, np.int32)[None, :]
        out, _ = self._fwd(self.params, self.new_cache(1), jnp.asarray(ids),
                           jnp.zeros((1,), jnp.int32))
        return np.asarray(out[0])

    def embeddings(self, token_ids: Sequence[int]) -> np.ndarray:
        """Per-token final hidden states (T, n_embd), after output_norm - the same values
        llama.cpp returns with embedding=True and pooling_type NONE."""
        ids = list(_to_ids(token_ids))
        n = len(ids)
        if n == 0:
            raise ValueError("empty input")
        pad_to = min(_bucket(n), self.max_seq_len)
        if n > pad_to:
            raise ValueError(f"input ({n} tokens) exceeds max_seq_len ({self.max_seq_len})")
        toks = np.zeros((1, pad_to), np.int32)
        toks[0, :n] = ids                       # padded to a bucket: one compile per bucket
        if not hasattr(self, "_hid"):
            self._hid = jax.jit(partial(forward, spec=self.spec, segments=self.segments,
                                        return_hidden=True), donate_argnums=(1,))
        out, _ = self._hid(self.params, self.new_cache(1), jnp.asarray(toks),
                           jnp.zeros((1,), jnp.int32), n_valid=jnp.array([n], jnp.int32))
        return np.asarray(out[0, :n])

    def hidden_states(self, token_ids: Sequence[int]) -> np.ndarray:
        """All hidden states (n_layers+1, T, n_embd) float32 in the Hugging Face
        `output_hidden_states` layout: [0] = input embeddings, [i] = output of layer i-1,
        [n_layers] = output_norm(last layer) (equal to embeddings())."""
        ids = list(_to_ids(token_ids))
        n = len(ids)
        if n == 0:
            raise ValueError("empty input")
        pad_to = min(_bucket(n), self.max_seq_len)
        if n > pad_to:
            raise ValueError(f"input ({n} tokens) exceeds max_seq_len ({self.max_seq_len})")
        toks = np.zeros((1, pad_to), np.int32)
        toks[0, :n] = ids
        if not hasattr(self, "_hall"):
            self._hall = jax.jit(partial(forward, spec=self.spec, segments=self.segments,
                                         return_layers=True), donate_argnums=(1,))
        out, _ = self._hall(self.params, self.new_cache(1), jnp.asarray(toks),
                            jnp.zeros((1,), jnp.int32), n_valid=jnp.array([n], jnp.int32))
        return np.asarray(out[:, 0, :n])

    def encode(self, text: str) -> list[int]:
        """Tokenize like llama.cpp: BOS follows the GGUF's own add_bos_token flag."""
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer loaded; pass token ids instead.")
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        bos = self.spec.bos_token_id
        if self.spec.add_bos and bos is not None and (not ids or ids[0] != bos):
            ids = [int(bos)] + ids
        return ids

    def decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True) if self.tokenizer else str(ids)

    # -------------------------------------------------------------- generate
    def stream(self, prompt, max_new_tokens: int = 128, *,
               temperature: float = 0.7, top_p: float = 0.9, top_k: int = 0,
               seed: int = 0, stop_ids: Sequence[int] | None = None) -> Iterator[int]:
        """Yield new token ids one at a time. `prompt`: text, ids, or tokenizer output."""
        ids = self.encode(prompt) if isinstance(prompt, str) else _to_ids(prompt)
        n = len(ids)
        if n == 0:
            raise ValueError("empty prompt")
        pad_to = min(_bucket(n), self.max_seq_len)
        if n > pad_to or n + max_new_tokens > self.max_seq_len:
            raise ValueError(f"prompt ({n}) + max_new_tokens ({max_new_tokens}) "
                             f"exceeds max_seq_len ({self.max_seq_len})")
        stop = set(self.spec.eos_token_ids if stop_ids is None else stop_ids)
        greedy = temperature <= 0
        use_top_p = (not greedy) and top_p < 1.0
        step = self._step_fn(greedy, int(top_k), use_top_p)

        # Prefill: pad prompt to a power-of-two bucket so compiles are reused.
        toks = np.zeros((1, pad_to), np.int32)
        toks[0, :n] = ids
        logits, cache = self._fwd(self.params, self.new_cache(1), jnp.asarray(toks),
                                  jnp.zeros((1,), jnp.int32), n_valid=jnp.array([n], jnp.int32))
        key = jax.random.PRNGKey(seed)
        key, sub = jax.random.split(key)
        nxt = _sample(logits[:, n - 1], sub, None if greedy else jnp.float32(temperature),
                      jnp.float32(top_p), int(top_k), use_top_p)
        pos = jnp.array([n], jnp.int32)
        temp, tp = jnp.float32(max(temperature, 1e-6)), jnp.float32(top_p)
        for i in range(max_new_tokens):
            # queue the next step on the TPU before reading this token back
            if i + 1 < max_new_tokens:
                nxt2, cache, pos, key = step(self.params, cache, nxt, pos, key, temp, tp)
            tok = int(nxt[0])
            yield tok
            if tok in stop or i + 1 >= max_new_tokens:
                return
            nxt = nxt2

    def chat(self, messages, max_new_tokens: int = 256, print_stream: bool = True, **kw):
        """messages: [{"role": "user", "content": "..."}] - uses the GGUF's chat template."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        kw.setdefault("temperature", 0.0)
        return self.generate(ids, max_new_tokens, print_stream=print_stream, **kw)

    def generate(self, prompt: str | Sequence[int], max_new_tokens: int = 128,
                 print_stream: bool = False, **kw):
        """Return generated text (or ids if no tokenizer) and print tokens/s."""
        out, t0, t_first, shown = [], time.time(), None, ""
        for tok in self.stream(prompt, max_new_tokens, **kw):
            if t_first is None:
                t_first = time.time()
            out.append(tok)
            if print_stream and self.tokenizer is not None:
                # decode the whole tail so multi-byte chars and leading spaces come out right
                text = self.decode(out)
                if not text.endswith("�"):
                    print(text[len(shown):], end="", flush=True)
                    shown = text
        dt = time.time() - (t_first or t0)
        if print_stream:
            print(f"\n[{len(out)} tokens, first token {(t_first or t0) - t0:.2f}s, "
                  f"{max(len(out) - 1, 0) / max(dt, 1e-9):.1f} tok/s]")
        return self.decode(out) if self.tokenizer is not None else out

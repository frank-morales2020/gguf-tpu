# gguf-tpu

Run GGUF (llama.cpp) models on Google TPUs with JAX. The same code also runs on GPU and CPU.

**Paper:** F. Morales Aguilera, *gguf-tpu: Running GGUF Models on Google TPUs with JAX*, Zenodo, 2026.
[https://zenodo.org/records/25105120](https://zenodo.org/records/25105120) ·
DOI [10.5281/zenodo.25105120](https://doi.org/10.5281/zenodo.25105120) (see [Citation](#citation)).

**Try it in Colab:** [`TPU_TEST.ipynb`](https://colab.research.google.com/github/frank-morales2020/AST/blob/main/TPU_TEST.ipynb)
(the *github-test* section installs gguf-tpu from this repository and runs CellGemma end to end).

## How it works

TPUs can't run llama.cpp's quantized kernels (Q4_K, Q6_K, MXFP4, ...). So `gguf-tpu`:

1. **Reads any GGUF file** and unpacks every llama.cpp quant type with `gguf-py`. Large tensors are processed in chunks on all CPU cores.
2. **Re-encodes the weights for the TPU** in one of three formats:
   - `bf16`: best quality
   - `int8`: half the memory
   - `int4`: a quarter of the memory, with group scales
   - `auto` (the default) picks the best format that fits.
3. **Runs a pure-JAX transformer that mirrors llama.cpp's compute graphs.** Each layer has its own configuration. Runs of identical layers are stacked and run with `lax.scan`, which keeps compile time low.
4. **Splits models across all TPU chips** automatically, with tensor parallelism for attention/FFN and expert parallelism for MoE.
5. **Builds the tokenizer from the vocab inside the GGUF file.** It matches llama.cpp on its official tokenizer test files, and PyTorch isn't needed. Gemma 4 vocabularies are built natively (no transformers at all), and user-defined tokens, such as the gene names added by CellGemma, are matched whole before BPE, as in llama.cpp.

## Supported architectures (all verified against llama.cpp)

| GGUF `general.architecture` | Models | Notable features |
|---|---|---|
| `llama` | Llama 1/2/3/3.1+, Mistral 7B, Mixtral (MoE) | RoPE frequency factors, MoE |
| `qwen2`, `qwen3` | Qwen1.5/2/2.5, Qwen3 dense | QKV bias, Q/K norm |
| `deepseek` | DeepSeek-MoE 16B | shared experts, dense first layers |
| `deepseek2` | DeepSeek-V2/V3-style MLA, Kimi-VL (text) | Multi-head Latent Attention (both tensor layouts), YaRN, sigmoid routing, expert groups |
| `gpt-oss` | gpt-oss-20b/120b | attention sinks, alternating sliding window, YaRN, `swiglu_oai`, expert biases |
| `gemma4` | Gemma 4 E2B/E4B/26B-A4B/31B, CellGemma E4B (gene vocabulary, see below) | per-layer embeddings, shared KV, mixed head sizes, dense + MoE branch, logit softcap |
| `glm4` | GLM-4-0414 | fused gate/up, post-norms, partial RoPE |
| `mistral3` | Mistral 3, Voxtral realtime (text decoder) | attention temperature, ada-norm |
| `bailingmoe2` | Ling/Ring 2.0, Sarvam | fused QKV, grouped sigmoid routing, expert bias |
| `qwen35` | Qwen3.5 dense (0.8B-27B) | Gated DeltaNet recurrent layers, gated attention, interleaved M-RoPE, padding-safe recurrent state |

**Not supported yet:**
- **Other recurrent hybrids:** `granitehybrid` (Mamba-2), `qwen35moe`.
- **Custom architectures that llama.cpp doesn't have.**
- **Vision/audio encoders:** only the text decoder of multimodal models runs.

## Install (Colab TPU / Cloud TPU VM)

```bash
pip install git+https://github.com/frank-morales2020/gguf-tpu.git transformers
```

Colab TPU runtimes already ship JAX for TPU. Don't reinstall `jax[tpu]` there.

## Use

```bash
python -m gguf_tpu model.gguf "Explain TPUs in one paragraph" --chat -n 200
python -m gguf_tpu model.gguf "Hello" --dtype int4 --ctx 4096
```

```python
from gguf_tpu import GGUFModel

m = GGUFModel.from_file("model.gguf")                  # weight_dtype="auto"
print(m.generate("The capital of France is", max_new_tokens=50, temperature=0.0))
```

**LoRA adapters** (llama.cpp's GGUF adapter format, applied at run time exactly like llama.cpp, so the
base weights stay loaded and adapters can be swapped):

```python
m = GGUFModel.from_file("base.gguf", lora="task_03-f32.gguf")
m.set_lora("task_07-f32.gguf")      # swap adapter; set_lora(None) removes it
```

**Embeddings**: per-token final hidden states, the same values as llama.cpp with
`embedding=True, pooling_type=LLAMA_POOLING_TYPE_NONE`:

```python
E = m.embeddings(m.encode("some text"))      # (n_tokens, n_embd), float32
```

**Hidden states of every layer**, in the Hugging Face `output_hidden_states` layout
(`[0]` = input embeddings, `[i]` = output of layer i-1, `[-1]` = final normed states):

```python
H = m.hidden_states(m.encode("some text"))   # (n_layers + 1, n_tokens, n_embd), float32
mid_mean = H[H.shape[0] // 2].mean(0)       # e.g. mean-pooled mid-layer features
```

## Memory guide (weights only; the KV cache comes on top)

| Params | bf16 | int8 | int4 | One v5e chip (16 GB)? |
|---|---|---|---|---|
| 0.5–3B | 1–6 GB | 0.5–3 GB | 0.3–1.7 GB | ✅ bf16 |
| 7–8B | ~16 GB | ~8 GB | ~4.5 GB | ✅ int8 |
| 16–21B (MoE) | 32–42 GB | 16–21 GB | 9–12 GB | ✅ int4 |
| 25–32B | 50–64 GB | 25–32 GB | 14–18 GB | ⚠️ int4 borderline; use v5e-4/8 |
| 70B+ | 140 GB+ | 70 GB+ | 39 GB+ | ❌ needs a multi-chip slice |

## Tests

```bash
python tests/test_against_reference.py   # NumPy reference (no llama.cpp needed)
python tests/test_vs_llamacpp.py          # every architecture vs llama.cpp (pip install llama-cpp-python)
python tests/test_lora_embed.py           # LoRA adapters + embeddings vs llama.cpp
python tests/test_hidden_states.py        # per-layer hidden states vs llama.cpp's l_out tensors
python tests/test_tokenizer_gemma4.py     # native Gemma 4 tokenizer + user-defined (gene) tokens vs llama.cpp
```

`test_vs_llamacpp.py` builds tiny random models of each architecture as real GGUF files, using llama.cpp's own tensor names, shapes and metadata. For each one it checks:
- **Accuracy:** gguf-tpu matches llama.cpp to cosine 1.000000 in float32, with identical greedy decoding (KV cache and MoE decode path).
- **Weight formats:** bf16 (2-device sharded), int8 and int4 all stay close to llama.cpp.

All 65 checks pass. (`tests/data/vocab-llama-spm.gguf` is llama.cpp's MIT-licensed tokenizer test vocab.)

`test_lora_embed.py` checks LoRA adapters (every matmul, token_embd, output, mixed ranks) and
per-token embeddings against llama.cpp on a `qwen35` and a `llama` model: cosine 1.000000 in float32,
identical greedy decoding with the adapter, and `set_lora(None)` restores the base model.

`test_hidden_states.py` captures every layer's output tensor (`l_out-i`) from llama.cpp's compute
graph and compares it with `hidden_states()` on `gemma4`, `llama` and `qwen35` models: cosine
1.000000 in float32 and ≥ 0.9995 in bf16 for every layer.

`test_tokenizer_gemma4.py` uses llama.cpp's Gemma 4 tokenizer test vocab (taken from a local
llama.cpp checkout or downloaded once): llama.cpp's own 46 test cases, 300 random texts against
llama-cpp-python, and a CellGemma-style vocab with gene names appended as user-defined tokens
(every gene is one token; 503/503 gene lists identical to llama.cpp).

**Models whose added tokens live inside the main vocabulary** (CellGemma's gene names, for
example) are written by llama.cpp's converter as ordinary tokens, so llama.cpp and gguf-tpu would
split them. Mark them `USER_DEFINED` in the GGUF's `tokenizer.ggml.token_type` (a metadata-only
edit) and both tokenize like the model's `tokenizer.json`.

### Real models, checked against llama.cpp (Colab TPU)

```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

%cd /content/drive/MyDrive/AST/gguf-tpu
!pip install -q gguf transformers sentencepiece huggingface_hub llama-cpp-python
%run tests/real_model_test.py             # all supported registry models that fit one chip
# or pick models:  %run tests/real_model_test.py gpt-oss-20b-topo-governed-cbp-new-version2-gguf
```

Results on a single TPU v5e chip, version 0.1 (before int4 and the new architectures):

| Model | Arch | Mode | Match with llama.cpp | Speed |
|---|---|---|---|---|
| qwen2.5-0.5b-topo-governed | qwen2 | bf16 | cos 0.9992 | 234 tok/s |
| TOPO2026 Qwen2.5-0.5B 13tasks | qwen2 | bf16 | cos 0.9993 | 228 tok/s |
| mistral-7b-text-to-sql (Q8_0) | llama | int8 | cos 1.0000 | 83 tok/s |
| certified-scorpion (BF16) | qwen2 | int8 | cos 0.9992 | 77 tok/s |

### Qwen3.5-4B with 13 LoRA adapters (classification)

[`gov-mask-qwen3p5-4b-text13-gguf`](https://huggingface.co/frankmorales2020/gov-mask-qwen3p5-4b-text13-gguf)
is one Qwen3.5-4B base GGUF with a rank-16 LoRA adapter and a linear head per task. On one TPU v5e
chip the Q4_K_M base loads once (bf16, 43 s) and `set_lora` swaps the adapter per task:

| Check | Result |
|---|---|
| Same base + adapter vs llama-cpp-python (3 tasks × 3 texts) | identical token ids, 9/9 same class, feature cos 0.9988–0.9993 |
| Mean accuracy, 13 tasks (500 test examples each) | 87.28% on the TPU vs 87.13% in the author's llama.cpp evaluation |
| Speed | 23 ms per text (median); adapter swap 0.1–4.8 s incl. download |

### CellGemma on the TPU (`google/cellgemma-e4b`)

CellGemma is Gemma 4 E4B with about 20,000 gene names added to its vocabulary (20,256 added tokens; 282,240 in all). Its
architecture is plain `gemma4`, so gguf-tpu runs it. Two things in the conversion need fixing:

1. **Converting to GGUF.** llama.cpp's `convert_hf_to_gguf.py` stops on CellGemma's
   `tokenizer_config.json`: it was saved with transformers 5.x, which stores `extra_special_tokens`
   as a list, and the older transformers that the converter installs expects a dict. Remove that
   key in a copy of the model folder (the tokens are also in `tokenizer.json`), then convert:

   ```python
   import os, json, shutil, subprocess
   from huggingface_hub import snapshot_download
   src, fix = snapshot_download("google/cellgemma-e4b"), "/content/cellgemma-src"
   shutil.rmtree(fix, ignore_errors=True); os.makedirs(fix)
   for f in os.listdir(src):
       if f != "tokenizer_config.json":
           os.symlink(os.path.realpath(os.path.join(src, f)), os.path.join(fix, f))
   tc = json.load(open(os.path.join(src, "tokenizer_config.json"))); tc.pop("extra_special_tokens", None)
   json.dump(tc, open(os.path.join(fix, "tokenizer_config.json"), "w"))
   subprocess.run(["python", "llama.cpp/convert_hf_to_gguf.py", fix, "--outtype", "bf16",
                   "--outfile", "cellgemma-e4b-bf16.gguf"], check=True)
   ```

2. **Gene tokens.** In `tokenizer.json` the gene names are added tokens (matched whole), but they
   also sit in the main vocabulary, so the converter writes them as ordinary tokens and both
   llama.cpp and gguf-tpu would split `XBP1` into `X`, `BP`, `1`. Mark them `USER_DEFINED`; this
   edits only the token-type metadata, in place:

   ```python
   import json, gguf
   tj = json.load(open(f"{src}/tokenizer.json"))
   rd = gguf.GGUFReader("cellgemma-e4b-bf16.gguf", "r+")
   tt = rd.fields["tokenizer.ggml.token_type"]
   for t in tj["added_tokens"]:
       cell = tt.parts[tt.data[t["id"]]]
       if not t["special"] and cell[0] == gguf.TokenType.NORMAL:
           cell[0] = gguf.TokenType.USER_DEFINED
   rd.data.flush()
   ```

Then use it like any other model. `hidden_states()` gives every layer for feature extraction:

```python
from gguf_tpu import GGUFModel
m = GGUFModel.from_file("cellgemma-e4b-bf16.gguf")          # int8 on one v5e chip (16 GB)
ids = m.encode("+XBP1 -HSPA5 +ATF4 -DDIT3")                 # each gene is one token
H = m.hidden_states(ids)                                   # (43, n_tokens, 2560)
features = [H[-1][-1], H[-1].mean(0), H[21].mean(0), H[31].mean(0)]
```

Checked on a TPU v5e chip (int8 weights) against llama.cpp 0.3.38 on the CPU, 21-token input:

| Check | Result |
|---|---|
| gguf-tpu and llama.cpp tokenization vs `tokenizer.json` | identical (503/503 test texts for llama.cpp) |
| Layers 1–41 vs llama.cpp's `l_out` tensors | cos ≥ 0.99905 |
| Final normed hidden states | cos 0.9914 |
| Last-token / mean features (final, layer 21, layer 31) | cos ≥ 0.9984 |
| Speed | 17–18 ms per input (all 43 hidden states) |

## Project layout

```
gguf_tpu/
  meta.py       GGUF metadata reader
  spec.py       per-architecture hparams -> ModelSpec / LayerCfg (mirrors llama.cpp)
  quant.py      bf16 / int8 / int4 weight formats and matmuls
  loader.py     chunked, parallel dequant + direct-to-device stacked layer weights
  model.py      JAX transformer: attention variants, MLA, MoE, Gemma 4 extras
  sharding.py   tensor/expert parallel layout across TPU chips
  tokenizer.py  tokenizer from the GGUF vocab, aligned with llama.cpp
  lora.py       llama.cpp LoRA adapters, applied at run time
  api.py        GGUFModel: from_file / generate / stream / logits / embeddings /
                hidden_states / set_lora
tests/
  test_vs_llamacpp.py, test_against_reference.py, test_lora_embed.py,
  test_hidden_states.py, test_tokenizer_gemma4.py, real_model_test.py
```

## Next steps

- **More recurrent hybrids:** `granitehybrid` (Mamba-2) and `qwen35moe`; a chunked parallel form of the Gated DeltaNet scan for faster prefill.
- **True 4-bit memory savings:** a Pallas kernel that keeps GGUF's 4-bit blocks packed in HBM.
- **Throughput:** batched / continuous-batching generation and a paged KV cache.

## Citation

If you use gguf-tpu, please cite the paper:

```bibtex
@misc{moralesaguilera2026ggufTPU,
  author    = {Morales Aguilera, Frank},
  title     = {gguf-tpu: Running GGUF Models on Google TPUs with JAX},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25105120},
  url       = {https://zenodo.org/records/25105120}
}
```

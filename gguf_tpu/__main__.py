"""Command line: python -m gguf_tpu model.gguf "Your prompt" [options]"""
import argparse

from .api import GGUFModel


def main():
    ap = argparse.ArgumentParser(prog="gguf_tpu", description="Run a GGUF model on TPU")
    ap.add_argument("model", help="path to .gguf file")
    ap.add_argument("prompt", help="prompt text")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=128)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "int8", "int4", "float32"])
    ap.add_argument("--ctx", type=int, default=2048, help="max sequence length (KV cache size)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chat", action="store_true", help="wrap prompt with the model's chat template")
    ap.add_argument("--no-shard", action="store_true", help="use one chip only")
    a = ap.parse_args()

    m = GGUFModel.from_file(a.model, weight_dtype=a.dtype, max_seq_len=a.ctx, shard=not a.no_shard)
    prompt = a.prompt
    if a.chat and m.tokenizer is not None and getattr(m.tokenizer, "chat_template", None):
        text = m.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        prompt = m.tokenizer.encode(text, add_special_tokens=False)  # template already has BOS
    m.generate(prompt, a.max_new_tokens, print_stream=True, temperature=a.temperature,
               top_p=a.top_p, top_k=a.top_k, seed=a.seed)


if __name__ == "__main__":
    main()

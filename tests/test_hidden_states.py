"""Per-layer hidden states (GGUFModel.hidden_states) checked against llama.cpp itself.

llama.cpp names every layer's output tensor "l_out-<il>" in its compute graph. This test
captures those tensors with llama.cpp's graph eval callback, and the final normed states
from llama.cpp's embedding output (pooling NONE), and compares them with gguf-tpu's
Hugging Face-layout hidden states:
  hs[i+1] == l_out-i  for i < L-1,   hs[L] == llama.cpp embeddings  (== embeddings()).

Run:  python tests/test_hidden_states.py
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_vs_llamacpp import load_vocab, zoo_gemma4, zoo_llama, zoo_qwen35  # noqa: E402

IDS = [1, 450, 7483, 310, 3444, 338, 263, 2217, 5094, 29889, 13, 4013, 338, 263, 1243, 29871]


class _T(ctypes.Structure):          # leading fields of struct ggml_tensor (stable layout)
    _fields_ = [("type", ctypes.c_int), ("buffer", ctypes.c_void_p),
                ("ne", ctypes.c_int64 * 4), ("nb", ctypes.c_size_t * 4)]


def llama_layer_outputs(path, ids):
    import llama_cpp
    lib_dir = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
    gb = ctypes.CDLL(os.path.join(lib_dir, "libggml-base.so"))
    gb.ggml_get_name.restype = ctypes.c_char_p
    gb.ggml_get_name.argtypes = [ctypes.c_void_p]
    gb.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                           ctypes.c_size_t]
    got = {}

    def want(name):
        return name.startswith("l_out-")

    @llama_cpp.ggml_backend_sched_eval_callback
    def cb(t, ask, _ud):
        name = gb.ggml_get_name(t).decode()
        if ask:
            return want(name)
        if want(name):
            s = _T.from_address(t)
            ne = [int(s.ne[i]) for i in range(4)]
            assert s.type == 0 and s.nb[0] == 4 and s.nb[1] == 4 * ne[0], (name, s.type)
            buf = np.empty(ne[1] * ne[0], np.float32)
            gb.ggml_backend_tensor_get(t, buf.ctypes.data, 0, buf.nbytes)
            got[name] = buf.reshape(ne[1], ne[0]).astype(np.float64)
        return True

    llama_cpp.llama_backend_init()
    mp = llama_cpp.llama_model_default_params()
    model = llama_cpp.llama_model_load_from_file(path.encode(), mp)
    if not model:
        raise RuntimeError("this llama.cpp build cannot load the model (architecture or tokenizer)")
    cp = llama_cpp.llama_context_default_params()
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 64
    cp.embeddings = True
    cp.pooling_type = llama_cpp.LLAMA_POOLING_TYPE_NONE
    if hasattr(cp, "flash_attn_type"):
        cp.flash_attn_type = 0
    cp.cb_eval = cb
    cp.cb_eval_user_data = None
    ctx = llama_cpp.llama_init_from_model(model, cp)
    if not ctx:
        llama_cpp.llama_model_free(model)
        raise RuntimeError("llama.cpp could not create a context")
    arr = (llama_cpp.llama_token * len(ids))(*ids)
    rc = llama_cpp.llama_decode(ctx, llama_cpp.llama_batch_get_one(arr, len(ids)))
    assert rc == 0, rc
    llama_cpp.llama_free(ctx)
    llama_cpp.llama_model_free(model)
    # final normed states: llama.cpp's embeddings output (pooling NONE)
    e = llama_cpp.Llama(model_path=path, embedding=True, n_ctx=64, n_batch=64, n_ubatch=64,
                        pooling_type=llama_cpp.LLAMA_POOLING_TYPE_NONE, verbose=False)
    e.reset()
    e.eval(ids)
    n = e.n_embd()
    ptr = llama_cpp.llama_get_embeddings(e.ctx)
    got["result_norm"] = np.ctypeslib.as_array(ptr, shape=(len(ids) * n,)).reshape(len(ids), n).astype(np.float64)
    e.close()
    return got


def cos_min(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.min(np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))))


def main():
    from gguf_tpu import GGUFModel
    vocab = load_vocab()
    tmp = tempfile.mkdtemp()
    fails = 0
    for name, make in (("gemma4", zoo_gemma4), ("llama", zoo_llama), ("qwen35", zoo_qwen35)):
        path = os.path.join(tmp, f"{name}.gguf")
        make().write(path, vocab)
        ref = llama_layer_outputs(path, IDS)
        L = sum(k.startswith("l_out-") for k in ref)
        for dtype, tol in (("float32", 0.99999), ("bf16", 0.999)):
            m = GGUFModel.from_file(path, weight_dtype=dtype, max_seq_len=64, load_tokenizer=False,
                                    verbose=False, shard=False)
            hs = m.hidden_states(IDS)
            assert hs.shape == (m.spec.n_layers + 1, len(IDS), m.spec.n_embd), hs.shape
            assert L == m.spec.n_layers, (L, m.spec.n_layers)
            cs = [cos_min(hs[i + 1], ref[f"l_out-{i}"]) for i in range(L - 1)]
            cf = cos_min(hs[L], ref["result_norm"])
            ce = cos_min(hs[L], m.embeddings(IDS))
            worst = min(cs + [cf])
            ok = worst >= tol and ce >= 0.999999
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'} {name:7s} {dtype:8s} layers 1..{L - 1} min_cos "
                  f"{min(cs):.6f}  final {cf:.6f}  final==embeddings() {ce:.6f}")
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

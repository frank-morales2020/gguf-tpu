"""GGUF metadata access (no tensors)."""
from __future__ import annotations

import gguf


def read_metadata(reader_or_path) -> dict:
    reader = gguf.GGUFReader(reader_or_path) if isinstance(reader_or_path, str) else reader_or_path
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


class HParams:
    """Helper for '{arch}.*' keys, mirroring llama.cpp's get_key / get_key_or_arr."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.arch = meta["general.architecture"]

    def get(self, suffix, default=None):
        return self.meta.get(f"{self.arch}.{suffix}", default)

    def has(self, suffix):
        return f"{self.arch}.{suffix}" in self.meta

    def per_layer(self, suffix, n, default=None):
        v = self.get(suffix, default)
        if isinstance(v, list):
            if len(v) < n:
                raise ValueError(f"{suffix}: array has {len(v)} entries, need {n}")
            return list(v[:n])
        return [v] * n

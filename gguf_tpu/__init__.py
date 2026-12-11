"""gguf_tpu - run GGUF (llama.cpp) models on Google TPUs with JAX."""
from .api import GGUFModel, pick_weight_dtype
from .loader import load_gguf
from .spec import SUPPORTED_ARCHS, LayerCfg, ModelSpec

__all__ = ["GGUFModel", "ModelSpec", "LayerCfg", "load_gguf", "SUPPORTED_ARCHS", "pick_weight_dtype"]
__version__ = "0.2.0"

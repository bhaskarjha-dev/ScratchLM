"""Clean-room modern decoder LM, KV cache, sampling, nanochat reference, and planted-bug suite."""

from scratchlm.model.config import LMConfig
from scratchlm.model.layers import (
    CausalSelfAttention,
    KVCache,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
)
from scratchlm.model.sampling import generate
from scratchlm.model.transformer import ScratchLM

__all__ = [
    "CausalSelfAttention",
    "KVCache",
    "LMConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "ScratchLM",
    "TransformerBlock",
    "generate",
]

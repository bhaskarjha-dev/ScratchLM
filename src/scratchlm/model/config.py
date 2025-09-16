"""Model architecture configuration and single-feature ablation presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

NormType = Literal["rmsnorm", "layernorm"]
MLPType = Literal["relu2", "swiglu"]
AblationArm = Literal["baseline", "no_rope", "layernorm", "mha"]


@dataclass(frozen=True)
class LMConfig:
    """Configuration for ScratchLM modern causal transformer decoder."""

    vocab_size: int = 32768
    sequence_len: int = 1024
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 2
    n_embd: int = 768
    head_dim: int | None = None
    mlp_type: MLPType = "relu2"
    norm_type: NormType = "rmsnorm"
    learnable_norm: bool = False
    use_rope: bool = True
    rope_theta: float = 10000.0
    qk_norm: bool = True
    softcap: float = 15.0
    tie_word_embeddings: bool = False
    window_pattern: str = "L"
    window_size: int | None = None
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd={self.n_embd} must be divisible by n_head={self.n_head}")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head={self.n_head} must be divisible by n_kv_head={self.n_kv_head}"
            )
        if self.head_dim is not None and self.head_dim * self.n_head != self.n_embd:
            raise ValueError("head_dim * n_head must equal n_embd")

    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim if self.head_dim is not None else self.n_embd // self.n_head

    @property
    def resolved_window_size(self) -> int:
        return self.window_size if self.window_size is not None else max(1, self.sequence_len // 2)

    def window_for_layer(self, layer_idx: int) -> int | None:
        """Return sliding-window size for `layer_idx`, or `None` for full causal attention."""
        pattern = self.window_pattern or "L"
        ch = pattern[layer_idx % len(pattern)].upper()
        if ch == "L":
            return None
        return self.resolved_window_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def nanochat_12l(
        cls,
        *,
        vocab_size: int = 32768,
        sequence_len: int = 1024,
        n_kv_head: int = 2,
        mlp_type: MLPType = "relu2",
    ) -> LMConfig:
        """12-layer decoder matched to nanochat (width 768, 6Q / 2KV heads, RoPE, RMSNorm)."""
        return cls(
            vocab_size=vocab_size,
            sequence_len=sequence_len,
            n_layer=12,
            n_head=6,
            n_kv_head=n_kv_head,
            n_embd=768,
            head_dim=128,
            mlp_type=mlp_type,
            norm_type="rmsnorm",
            learnable_norm=False,
            use_rope=True,
            qk_norm=True,
            softcap=15.0,
            tie_word_embeddings=False,
            window_pattern="L",
        )

    @classmethod
    def tiny(cls, *, vocab_size: int = 512, sequence_len: int = 128) -> LMConfig:
        """Small fast CPU configuration for unit, parity, planted-bug, and gloo tests."""
        return cls(
            vocab_size=vocab_size,
            sequence_len=sequence_len,
            n_layer=2,
            n_head=4,
            n_kv_head=2,
            n_embd=128,
            head_dim=32,
            mlp_type="relu2",
            norm_type="rmsnorm",
            learnable_norm=False,
            use_rope=True,
            qk_norm=True,
            softcap=15.0,
            tie_word_embeddings=False,
            window_pattern="L",
        )

    def with_ablation(self, arm: AblationArm) -> LMConfig:
        """Return single-feature removal configuration preserving all other hyperparameters."""
        if arm == "baseline":
            return self
        if arm == "no_rope":
            return replace(self, use_rope=False)
        if arm == "layernorm":
            return replace(self, norm_type="layernorm", learnable_norm=True)
        if arm == "mha":
            return replace(self, n_kv_head=self.n_head)
        raise ValueError(f"Unknown ablation arm: {arm}")

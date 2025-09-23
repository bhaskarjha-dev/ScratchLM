"""First-principles decoder building blocks: RMSNorm, RoPE, GQA, KV cache, ReLU2/SwiGLU."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from scratchlm.model.config import LMConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (optional learnable scale)."""

    def __init__(self, dim: int, eps: float = 1e-6, learnable: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.learnable = learnable
        self.weight: nn.Parameter | None
        if learnable:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(dtype=x.dtype)
        if self.weight is not None:
            out = out * self.weight.to(dtype=x.dtype)
        return out


def build_norm(cfg: LMConfig) -> nn.Module:
    """Instantiate configured normalization module (`rmsnorm` or `layernorm`)."""
    if cfg.norm_type == "layernorm":
        return nn.LayerNorm(cfg.n_embd, eps=cfg.rms_norm_eps, elementwise_affine=cfg.learnable_norm)
    return RMSNorm(cfg.n_embd, eps=cfg.rms_norm_eps, learnable=cfg.learnable_norm)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) cos/sin cache."""

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        end = offset + seq_len
        if end > self.cos.size(0):
            raise ValueError(f"Sequence offset+len={end} exceeds RoPE cache {self.cos.size(0)}")
        return self.cos[offset:end], self.sin[offset:end]


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply split-half rotary embeddings to tensor of shape `(B, H, T, D)`."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos_b = cos.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    sin_b = sin.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    y1 = x1 * cos_b - x2 * sin_b
    y2 = x1 * sin_b + x2 * cos_b
    return torch.cat((y1, y2), dim=-1)


@dataclass
class KVCache:
    """Pre-allocated per-layer key/value cache for autoregressive decoding."""

    k_cache: list[torch.Tensor]
    v_cache: list[torch.Tensor]
    seq_pos: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        n_layer: int,
        batch_size: int,
        n_kv_head: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> KVCache:
        shape = (batch_size, n_kv_head, max_seq_len, head_dim)
        k_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        v_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        return cls(k_cache=k_cache, v_cache=v_cache, seq_pos=0)

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write `(B, H_kv, T, D)` keys/values at `seq_pos` and return full valid prefix."""
        t = k.size(2)
        end = self.seq_pos + t
        if end > self.k_cache[layer_idx].size(2):
            raise ValueError(
                f"KVCache capacity exceeded: pos={self.seq_pos} + T={t} > {self.k_cache[layer_idx].size(2)}"
            )
        self.k_cache[layer_idx][:, :, self.seq_pos : end, :] = k
        self.v_cache[layer_idx][:, :, self.seq_pos : end, :] = v
        return (
            self.k_cache[layer_idx][:, :, :end, :],
            self.v_cache[layer_idx][:, :, :end, :],
        )

    def advance(self, n_tokens: int) -> None:
        self.seq_pos += n_tokens

    def reset(self) -> None:
        self.seq_pos = 0


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand `(B, H_kv, T, D)` into `(B, H_kv * n_rep, T, D)` for GQA."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def build_causal_mask(
    q_len: int,
    k_len: int,
    *,
    offset: int,
    window_size: int | None,
    device: torch.device,
) -> torch.Tensor:
    """Build boolean attention mask `(q_len, k_len)` where `True` means allowed."""
    q_pos = torch.arange(offset, offset + q_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    allowed = k_pos <= q_pos
    if window_size is not None:
        allowed = allowed & ((q_pos - k_pos) < window_size)
    return allowed


class CausalSelfAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE, optional QK-norm, and KV cache."""

    def __init__(self, cfg: LMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.resolved_head_dim
        self.n_rep = self.n_head // self.n_kv_head
        self.use_rope = cfg.use_rope
        self.qk_norm = cfg.qk_norm
        self.rms_norm_eps = cfg.rms_norm_eps
        self.dropout = cfg.dropout
        self.window_size = cfg.window_for_layer(layer_idx)

        self.c_q = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, cfg.n_embd, bias=False)

        self.q_norm_mod = (
            RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, learnable=False)
            if self.qk_norm
            else nn.Identity()
        )
        self.k_norm_mod = (
            RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, learnable=False)
            if self.qk_norm
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.c_q(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.c_k(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.c_v(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        offset = kv_cache.seq_pos if kv_cache is not None else 0
        if self.use_rope:
            cos, sin = rope(seq_len, offset=offset)
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        if self.qk_norm:
            q = self.q_norm_mod(q)
            k = self.k_norm_mod(k)

        if kv_cache is not None:
            k_full, v_full = kv_cache.update(self.layer_idx, k, v)
        else:
            k_full, v_full = k, v

        k_exp = repeat_kv(k_full, self.n_rep)
        v_exp = repeat_kv(v_full, self.n_rep)
        drop_p = self.dropout if self.training else 0.0

        if kv_cache is None and self.window_size is None:
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, dropout_p=drop_p)
        else:
            k_len = k_exp.size(2)
            mask = build_causal_mask(
                seq_len,
                k_len,
                offset=offset,
                window_size=self.window_size,
                device=x.device,
            )
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=mask, is_causal=False, dropout_p=drop_p
            )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.head_dim)
        return self.c_proj(y)


class ReLU2MLP(nn.Module):
    """Squared ReLU feed-forward block matching nanochat (`4x` width, no bias)."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward block with 64-aligned `8/3 * d_model` hidden dimension."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        raw_hidden = math.ceil((8 * cfg.n_embd) / 3)
        hidden = ((raw_hidden + 63) // 64) * 64
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block combining GQA attention and configured MLP."""

    def __init__(self, cfg: LMConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = build_norm(cfg)
        self.attn = CausalSelfAttention(cfg, layer_idx=layer_idx)
        self.ln_2 = build_norm(cfg)
        self.mlp: nn.Module = SwiGLUMLP(cfg) if cfg.mlp_type == "swiglu" else ReLU2MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), rope=rope, kv_cache=kv_cache)
        x = x + self.mlp(self.ln_2(x))
        return x

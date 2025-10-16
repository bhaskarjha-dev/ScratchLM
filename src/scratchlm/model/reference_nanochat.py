"""Standalone nanochat-faithful reference model and logit/bpb parity comparator."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from scratchlm.model.config import LMConfig
from scratchlm.model.layers import apply_rotary_emb, repeat_kv
from scratchlm.model.transformer import ScratchLM


def _rms_norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.size(-1),), eps=eps).to(dtype=x.dtype)


class _RefAttention(nn.Module):
    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.resolved_head_dim
        self.c_q = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, cfg.n_embd, bias=False)
        self.use_rope = cfg.use_rope
        self.qk_norm = cfg.qk_norm
        self.eps = cfg.rms_norm_eps

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.c_q(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.c_k(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.c_v(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)
        if self.qk_norm:
            q = _rms_norm_ref(q, self.eps)
            k = _rms_norm_ref(k, self.eps)
        k = repeat_kv(k, self.n_head // self.n_kv_head)
        v = repeat_kv(v, self.n_head // self.n_kv_head)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim))


class _RefMLP(nn.Module):
    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class _RefBlock(nn.Module):
    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.attn = _RefAttention(cfg)
        self.mlp = _RefMLP(cfg)
        self.eps = cfg.rms_norm_eps

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(_rms_norm_ref(x, self.eps), cos, sin)
        x = x + self.mlp(_rms_norm_ref(x, self.eps))
        return x


class NanochatReferenceLM(nn.Module):
    """Independent reference implementation of nanochat's decoder equations."""

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        head_dim = cfg.resolved_head_dim
        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(cfg.sequence_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([_RefBlock(cfg) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        import math

        resid_std = 0.02 / math.sqrt(2 * max(1, self.cfg.n_layer))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = resid_std if name.endswith("c_proj") else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        t = idx.size(1)
        x = _rms_norm_ref(self.wte(idx), self.cfg.rms_norm_eps)
        cos = self.cos[:t]
        sin = self.sin[:t]
        for block in self.blocks:
            x = block(x, cos, sin)
        x = _rms_norm_ref(x, self.cfg.rms_norm_eps)
        logits = self.lm_head(x)
        if self.cfg.softcap > 0.0:
            cap = float(self.cfg.softcap)
            logits = cap * torch.tanh(logits.float() / cap)
        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss


def copy_scratch_to_nanochat_ref(src: ScratchLM, dst: NanochatReferenceLM) -> None:
    """Copy weights from ScratchLM (relu2 + functional rmsnorm) into NanochatReferenceLM."""
    if src.cfg.mlp_type != "relu2" or src.cfg.norm_type != "rmsnorm" or src.cfg.learnable_norm:
        raise ValueError("Reference parity requires relu2 + functional rmsnorm configuration.")
    with torch.no_grad():
        dst.wte.weight.copy_(src.wte.weight)
        dst.lm_head.weight.copy_(src.lm_head.weight)
        for s_blk, d_blk in zip(src.blocks, dst.blocks, strict=True):
            assert isinstance(d_blk, _RefBlock)
            s_attn = s_blk.attn  # type: ignore[union-attr]
            s_mlp = s_blk.mlp  # type: ignore[union-attr]
            d_blk.attn.c_q.weight.copy_(s_attn.c_q.weight)  # type: ignore[union-attr]
            d_blk.attn.c_k.weight.copy_(s_attn.c_k.weight)  # type: ignore[union-attr]
            d_blk.attn.c_v.weight.copy_(s_attn.c_v.weight)  # type: ignore[union-attr]
            d_blk.attn.c_proj.weight.copy_(s_attn.c_proj.weight)  # type: ignore[union-attr]
            d_blk.mlp.c_fc.weight.copy_(s_mlp.c_fc.weight)  # type: ignore[union-attr]
            d_blk.mlp.c_proj.weight.copy_(s_mlp.c_proj.weight)  # type: ignore[union-attr]


@torch.inference_mode()
def check_logit_and_loss_parity(
    scratch: ScratchLM,
    ref: NanochatReferenceLM,
    idx: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[float, float]:
    """Return `(max_logit_abs_diff, abs_loss_diff)` between ScratchLM and NanochatReferenceLM."""
    scratch.eval()
    ref.eval()
    copy_scratch_to_nanochat_ref(scratch, ref)
    s_logits, s_loss = scratch(idx, targets)
    r_logits, r_loss = ref(idx, targets)
    assert s_loss is not None and r_loss is not None
    max_diff = float((s_logits - r_logits).abs().max().item())
    loss_diff = float((s_loss - r_loss).abs().item())
    return max_diff, loss_diff

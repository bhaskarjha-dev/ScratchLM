"""ScratchLM decoder model, parameter accounting, FLOP estimation, and safetensors IO."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from scratchlm.model.config import LMConfig
from scratchlm.model.layers import KVCache, RotaryEmbedding, TransformerBlock, build_norm


class ScratchLM(nn.Module):
    """Causal decoder language model with RoPE, RMSNorm, GQA, KV cache, and logit softcap."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.emb_norm = build_norm(cfg)
        self.rope = RotaryEmbedding(
            head_dim=cfg.resolved_head_dim,
            max_seq_len=cfg.sequence_len,
            theta=cfg.rope_theta,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layer)]
        )
        self.ln_f = build_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight
        self.gradient_checkpointing = False
        self.init_weights()

    def init_weights(self) -> None:
        """Initialize weights with scaled residual projections for stable pre-training."""
        resid_std = 0.02 / math.sqrt(2 * max(1, self.cfg.n_layer))
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = resid_std if name.endswith(("c_proj", "w2")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def allocate_kv_cache(
        self,
        *,
        batch_size: int,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> KVCache:
        """Allocate per-layer KV cache sized for `batch_size` and `max_seq_len`."""
        return KVCache.allocate(
            n_layer=self.cfg.n_layer,
            batch_size=batch_size,
            n_kv_head=self.cfg.n_kv_head,
            max_seq_len=max_seq_len or self.cfg.sequence_len,
            head_dim=self.cfg.resolved_head_dim,
            dtype=dtype or self.wte.weight.dtype,
            device=device or self.wte.weight.device,
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kv_cache: KVCache | None = None,
        loss_reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run forward pass on token indices `(B, T)` and optionally compute cross-entropy loss."""
        x = self.emb_norm(self.wte(idx))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and kv_cache is None:
                x = grad_checkpoint(block, x, self.rope, None, use_reentrant=False)
            else:
                x = block(x, rope=self.rope, kv_cache=kv_cache)

        if kv_cache is not None:
            kv_cache.advance(idx.size(1))

        x = self.ln_f(x)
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
                reduction=loss_reduction,
            )
        return logits, loss

    def count_parameters(self, *, non_embedding: bool = False) -> int:
        """Count total or non-embedding parameters without double-counting tied embeddings."""
        seen: set[int] = set()
        total = 0
        for name, param in self.named_parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            if non_embedding and name.startswith("wte."):
                continue
            total += param.numel()
        return total

    def estimate_flops_per_token(self) -> int:
        """Estimate training FLOPs per token (`6 * N_non_emb + 12 * L * H * Q * T`)."""
        n_params = self.count_parameters(non_embedding=False)
        emb_params = self.wte.weight.numel()
        n_non_emb = max(0, n_params - emb_params)
        n_layers = self.cfg.n_layer
        n_heads = self.cfg.n_head
        d_head = self.cfg.resolved_head_dim
        seq_t = self.cfg.sequence_len
        return 6 * n_non_emb + 12 * n_layers * n_heads * d_head * seq_t

    def save_pretrained(self, out_dir: str | Path) -> Path:
        """Save config JSON and safetensors weights cleanly (zero pickle)."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text(
            json.dumps(self.cfg.to_dict(), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        # Avoid shared-tensor aliasing errors when embeddings are tied.
        state = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not (self.cfg.tie_word_embeddings and k == "lm_head.weight")
        }
        save_safetensors(state, str(target / "model.safetensors"))
        return target

    @classmethod
    def load_pretrained(
        cls, src_dir: str | Path, *, device: torch.device | str = "cpu"
    ) -> ScratchLM:
        """Load ScratchLM from config.json and model.safetensors."""
        src = Path(src_dir)
        cfg_dict = json.loads((src / "config.json").read_text(encoding="utf-8"))
        cfg = LMConfig(**cfg_dict)
        model = cls(cfg)
        state = load_safetensors(str(src / "model.safetensors"), device="cpu")
        if cfg.tie_word_embeddings and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["wte.weight"]
        model.load_state_dict(state, strict=True)
        return model.to(device=device)

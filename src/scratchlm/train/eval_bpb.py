"""Tokenizer-agnostic bits-per-byte (BPB) evaluator."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_bpb(
    total_loss_nats: float,
    total_utf8_bytes: int,
) -> float:
    """Convert summed cross-entropy loss in nats over UTF-8 bytes into bits per byte."""
    if total_utf8_bytes <= 0:
        raise ValueError("total_utf8_bytes must be positive to compute bits per byte.")
    return total_loss_nats / (math.log(2.0) * float(total_utf8_bytes))


@torch.inference_mode()
def evaluate_model_bpb(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    token_byte_lengths: Sequence[int],
    *,
    max_batches: int | None = None,
    ignore_index: int = -100,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate validation loss, perplexity, and tokenizer-agnostic bits per byte (BPB)."""
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        byte_lut = torch.tensor(token_byte_lengths, dtype=torch.float64, device=device)
        total_nats = 0.0
        total_bytes = 0.0
        total_tokens = 0

        for idx, (x, y) in enumerate(batches):
            if max_batches is not None and idx >= max_batches:
                break
            x = x.to(device=device, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype or torch.float32,
                enabled=amp_dtype is not None and device.type == "cuda",
            ):
                logits, _ = model(x)
            flat_logits = logits.float().reshape(-1, logits.size(-1))
            flat_targets = y.reshape(-1)
            valid_mask = flat_targets != ignore_index
            if not bool(valid_mask.any()):
                continue
            valid_targets = flat_targets[valid_mask]
            per_tok_loss = F.cross_entropy(
                flat_logits[valid_mask],
                valid_targets,
                reduction="sum",
            )
            total_nats += float(per_tok_loss.item())
            total_bytes += float(byte_lut[valid_targets].sum().item())
            total_tokens += valid_targets.numel()

        if total_tokens == 0 or total_bytes <= 0:
            raise ValueError("No valid target bytes encountered during BPB evaluation.")
        mean_nats = total_nats / float(total_tokens)
        return {
            "val_loss_nats": mean_nats,
            "val_ppl": math.exp(min(mean_nats, 20.0)),
            "val_bpb": compute_bpb(total_nats, int(total_bytes)),
            "eval_tokens": float(total_tokens),
            "eval_bytes": float(total_bytes),
        }
    finally:
        if was_training:
            model.train()

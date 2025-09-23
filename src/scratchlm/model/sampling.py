"""Autoregressive KV-cached decoding and nucleus/top-k sampling loop."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from scratchlm.model.transformer import ScratchLM


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample next token IDs `(B, 1)` from final-step logits `(B, V)`."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / float(temperature)
    if top_k is not None and 0 < top_k < scaled.size(-1):
        kth_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = kth_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        # Always keep at least the highest-probability token.
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.inference_mode()
def generate(
    model: ScratchLM,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    eos_token_id: int | None = None,
    use_kv_cache: bool = True,
    seed: int | None = None,
) -> torch.Tensor:
    """Generate autoregressive continuations from prompt token IDs `(B, T_prompt)`."""
    was_training = model.training
    model.eval()
    try:
        bsz, prompt_len = prompt_ids.shape
        max_ctx = min(model.cfg.sequence_len, prompt_len + max_new_tokens)
        if prompt_len > model.cfg.sequence_len:
            prompt_ids = prompt_ids[:, -model.cfg.sequence_len :]
            prompt_len = prompt_ids.size(1)

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device=prompt_ids.device)
            gen.manual_seed(seed)

        out = prompt_ids.clone()
        finished = torch.zeros(bsz, dtype=torch.bool, device=prompt_ids.device)

        if use_kv_cache:
            cache = model.allocate_kv_cache(
                batch_size=bsz,
                max_seq_len=max_ctx,
                dtype=model.wte.weight.dtype,
                device=prompt_ids.device,
            )
            logits, _ = model(out, kv_cache=cache)
            next_logits = logits[:, -1, :]
            steps = max(0, max_ctx - prompt_len)
            for _ in range(steps):
                next_tok = sample_next_token(
                    next_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=gen,
                )
                out = torch.cat((out, next_tok), dim=1)
                if eos_token_id is not None:
                    finished = finished | (next_tok.squeeze(-1) == eos_token_id)
                    if bool(finished.all()):
                        break
                if cache.seq_pos >= max_ctx:
                    break
                logits, _ = model(next_tok, kv_cache=cache)
                next_logits = logits[:, -1, :]
            return out

        steps = max(0, max_ctx - prompt_len)
        for _ in range(steps):
            window = out[:, -model.cfg.sequence_len :]
            logits, _ = model(window)
            next_tok = sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=gen,
            )
            out = torch.cat((out, next_tok), dim=1)
            if eos_token_id is not None:
                finished = finished | (next_tok.squeeze(-1) == eos_token_id)
                if bool(finished.all()):
                    break
        return out
    finally:
        if was_training:
            model.train()

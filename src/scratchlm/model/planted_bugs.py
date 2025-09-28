"""Planted-bug injectors and invariant detectors for silent transformer bug regressions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F

from scratchlm.model.config import LMConfig
from scratchlm.model.reference_nanochat import NanochatReferenceLM, check_logit_and_loss_parity
from scratchlm.model.transformer import ScratchLM

PlantedBugKind = Literal[
    "broken_rope",
    "leaky_causal_mask",
    "unshifted_targets",
    "stale_kv_cache",
    "bad_gqa_broadcast",
    "broken_rmsnorm",
]


def _make_faulty_model(bug: PlantedBugKind | None, cfg: LMConfig) -> ScratchLM:
    torch.manual_seed(1234)
    model = ScratchLM(cfg)
    model.eval()
    if bug == "broken_rope":
        # Corrupt RoPE buffer so positions collapse to identity.
        model.rope.cos.fill_(1.0)
        model.rope.sin.zero_()
    elif bug == "bad_gqa_broadcast":
        # Replace GQA repeat_kv logic by corrupting attention forward to slice/broadcast wrong heads.
        for blk in model.blocks:
            orig_attn = blk.attn  # type: ignore[union-attr]
            orig_forward: Callable[..., torch.Tensor] = orig_attn.forward  # type: ignore[assignment]

            def _bad_gqa_forward(
                x: torch.Tensor,
                rope: object,
                kv_cache: object = None,
                _orig: Callable[..., torch.Tensor] = orig_forward,
                _mod: object = orig_attn,
            ) -> torch.Tensor:
                b, t, _ = x.shape
                q = _mod.c_q(x).view(b, t, _mod.n_head, _mod.head_dim).transpose(1, 2)  # type: ignore[attr-defined]
                k = _mod.c_k(x).view(b, t, _mod.n_kv_head, _mod.head_dim).transpose(1, 2)  # type: ignore[attr-defined]
                v = _mod.c_v(x).view(b, t, _mod.n_kv_head, _mod.head_dim).transpose(1, 2)  # type: ignore[attr-defined]
                cos, sin = rope(t, offset=0)  # type: ignore[misc]
                from scratchlm.model.layers import apply_rotary_emb

                q = apply_rotary_emb(q, cos, sin)
                k = apply_rotary_emb(k, cos, sin)
                # Bug: contiguous repeat across whole head dim instead of repeat_interleave per KV head.
                k_wrong = k.repeat(1, _mod.n_rep, 1, 1)  # type: ignore[attr-defined]
                v_wrong = v.repeat(1, _mod.n_rep, 1, 1)  # type: ignore[attr-defined]
                y = F.scaled_dot_product_attention(q, k_wrong, v_wrong, is_causal=True)
                return _mod.c_proj(y.transpose(1, 2).contiguous().view(b, t, -1))  # type: ignore[attr-defined]

            orig_attn.forward = _bad_gqa_forward  # type: ignore[method-assign]
    elif bug == "leaky_causal_mask":
        for blk in model.blocks:
            orig_attn = blk.attn  # type: ignore[union-attr]

            def _leaky_forward(
                x: torch.Tensor,
                rope: object,
                kv_cache: object = None,
                _mod: object = orig_attn,
            ) -> torch.Tensor:
                b, t, _ = x.shape
                q = _mod.c_q(x).view(b, t, _mod.n_head, _mod.head_dim).transpose(1, 2)  # type: ignore[attr-defined]
                k = _mod.c_k(x).view(b, t, _mod.n_kv_head, _mod.head_dim).transpose(1, 2)  # type: ignore[attr-defined]
                v = _mod.c_v(x).view(b, t, _mod.n_kv_head, _mod.head_dim).transpose(1, 2)  # type: ignore[attr-defined]
                from scratchlm.model.layers import repeat_kv

                k = repeat_kv(k, _mod.n_rep)  # type: ignore[attr-defined]
                v = repeat_kv(v, _mod.n_rep)  # type: ignore[attr-defined]
                # Bug: is_causal=False leaks future tokens!
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                return _mod.c_proj(y.transpose(1, 2).contiguous().view(b, t, -1))  # type: ignore[attr-defined]

            orig_attn.forward = _leaky_forward  # type: ignore[method-assign]
    elif bug == "broken_rmsnorm":
        # Replace emb_norm with mean-subtracting norm without scaling.
        class _BrokenNorm(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x - x.mean(dim=-1, keepdim=True)

        model.emb_norm = _BrokenNorm()
    return model


def verify_all_model_invariants(bug: PlantedBugKind | None = None) -> tuple[bool, list[str]]:
    """Run invariant suite against clean model or a deliberately planted bug.

    Returns `(passed, failure_reasons)`. Clean model must return `(True, [])`; every
    planted bug must return `(False, [non-empty])`.
    """
    cfg = LMConfig.tiny(vocab_size=128, sequence_len=32)
    model = _make_faulty_model(bug, cfg)
    failures: list[str] = []

    torch.manual_seed(7)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))
    x = tokens[:, :-1]
    y = tokens[:, 1:]

    # 1. Reference logit & loss parity check (catches RoPE, GQA, RMSNorm, mask bugs).
    ref = NanochatReferenceLM(cfg)
    max_diff, loss_diff = check_logit_and_loss_parity(model, ref, x, y)
    if max_diff > 1e-4 or loss_diff > 1e-4:
        failures.append(f"Reference logit parity failed: max_diff={max_diff:.6f}")

    # 2. Causal mask future-token invariance check.
    tokens_perturbed = tokens.clone()
    tokens_perturbed[:, -2] = (tokens_perturbed[:, -2] + 17) % cfg.vocab_size
    with torch.inference_mode():
        logits_a, _ = model(tokens[:, :-1])
        logits_b, _ = model(tokens_perturbed[:, :-1])
    prefix_diff = float((logits_a[:, :-2, :] - logits_b[:, :-2, :]).abs().max().item())
    if prefix_diff > 1e-5:
        failures.append(f"Causal mask leakage detected: prefix_diff={prefix_diff:.6f}")

    # 3. Target shift check (predicting x[t] at step t gives near-zero loss on copy bug).
    target_used = x if bug == "unshifted_targets" else y
    with torch.inference_mode():
        logits, loss_val = model(x, target_used)
        assert loss_val is not None
        # Check cross-entropy against genuinely shifted target vs unshifted echo.
        shifted_ce = float(F.cross_entropy(logits.view(-1, cfg.vocab_size), y.reshape(-1)).item())
        if abs(float(loss_val.item()) - shifted_ce) > 1e-5:
            failures.append("Target shift mismatch: loss does not match next-token shifted CE")

    # 4. KV-cache incremental decoding equivalence check.
    with torch.inference_mode():
        prompt = tokens[:1, :10]
        full_logits, _ = model(prompt)
        cache = model.allocate_kv_cache(batch_size=1, max_seq_len=16, dtype=torch.float32)
        if bug == "stale_kv_cache":
            # Simulate bug where cache.seq_pos fails to advance / stays at 0.
            _logits_prefill, _ = model(prompt[:, :5], kv_cache=cache)
            cache.seq_pos = 0
            cached_step, _ = model(prompt[:, 5:], kv_cache=cache)
        else:
            _, _ = model(prompt[:, :5], kv_cache=cache)
            cached_step, _ = model(prompt[:, 5:], kv_cache=cache)
        kv_diff = float((full_logits[:, 5:, :] - cached_step).abs().max().item())
        if kv_diff > 1e-4:
            failures.append(f"KV cache decode divergence: max_diff={kv_diff:.6f}")

    return len(failures) == 0, failures

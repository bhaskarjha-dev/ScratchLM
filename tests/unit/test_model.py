"""Unit tests for ScratchLM blocks, KV cache, sampling loop, and nanochat parity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scratchlm.model import LMConfig, ScratchLM, generate
from scratchlm.model.reference_nanochat import NanochatReferenceLM, check_logit_and_loss_parity

pytestmark = pytest.mark.unit


def test_nanochat_12l_config_and_ablation_toggles() -> None:
    base = LMConfig.nanochat_12l()
    assert base.n_layer == 12
    assert base.n_embd == 768
    assert base.n_head == 6
    assert base.n_kv_head == 2
    assert base.resolved_head_dim == 128

    no_rope = base.with_ablation("no_rope")
    assert not no_rope.use_rope
    assert no_rope.norm_type == "rmsnorm"

    ln = base.with_ablation("layernorm")
    assert ln.norm_type == "layernorm"
    assert ln.use_rope

    mha = base.with_ablation("mha")
    assert mha.n_kv_head == 6


def test_logit_parity_with_nanochat_reference() -> None:
    cfg = LMConfig.tiny(vocab_size=256, sequence_len=32)
    scratch = ScratchLM(cfg)
    ref = NanochatReferenceLM(cfg)
    torch.manual_seed(99)
    tokens = torch.randint(0, cfg.vocab_size, (2, 20))
    max_diff, loss_diff = check_logit_and_loss_parity(scratch, ref, tokens[:, :-1], tokens[:, 1:])
    assert max_diff < 1e-5
    assert loss_diff < 1e-5


def test_kv_cache_matches_full_forward_and_greedy_sampling() -> None:
    cfg = LMConfig.tiny(vocab_size=128, sequence_len=32)
    model = ScratchLM(cfg)
    model.eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    out_cached = generate(model, prompt, max_new_tokens=6, temperature=0.0, use_kv_cache=True)
    out_uncached = generate(model, prompt, max_new_tokens=6, temperature=0.0, use_kv_cache=False)
    assert torch.equal(out_cached, out_uncached)
    assert out_cached.shape == (1, 14)


def test_sampling_top_k_top_p_seeded_reproducibility() -> None:
    cfg = LMConfig.tiny(vocab_size=128, sequence_len=32)
    model = ScratchLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 6))
    a = generate(model, prompt, max_new_tokens=5, temperature=0.8, top_k=16, top_p=0.9, seed=123)
    b = generate(model, prompt, max_new_tokens=5, temperature=0.8, top_k=16, top_p=0.9, seed=123)
    assert torch.equal(a, b)


def test_swiglu_and_safetensors_roundtrip(tmp_path: Path) -> None:
    cfg = LMConfig(
        vocab_size=128,
        sequence_len=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        mlp_type="swiglu",
        norm_type="layernorm",
        learnable_norm=True,
        tie_word_embeddings=True,
    )
    model = ScratchLM(cfg)
    model.eval()
    ckpt_dir = model.save_pretrained(tmp_path / "ckpt")
    assert (ckpt_dir / "model.safetensors").exists()
    reloaded = ScratchLM.load_pretrained(ckpt_dir)
    reloaded.eval()

    x = torch.randint(0, 128, (2, 12))
    with torch.inference_mode():
        l1, _ = model(x)
        l2, _ = reloaded(x)
    assert torch.allclose(l1, l2, atol=1e-6)
    assert model.estimate_flops_per_token() > 0

"""Unit tests for SHA-256 splitting, uint16 shard writing, and batch loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from scratchlm.data import (
    PackedShardBatcher,
    assign_split,
    generate_synthetic_pretrain_docs,
    load_shard_manifest,
    prepare_pretrain_dataset,
)

pytestmark = pytest.mark.unit


def test_sha256_split_is_deterministic_and_disjoint() -> None:
    docs = generate_synthetic_pretrain_docs(n_docs=200, seed=42)
    splits_first = {d: assign_split(d) for d in docs}
    splits_second = {d: assign_split(d) for d in docs}
    assert splits_first == splits_second
    assert {"tokenizer", "train", "val"}.issubset(set(splits_first.values()))


def test_prepare_synthetic_shards_and_batcher(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    tok_path = tmp_path / "tokenizer.json"
    tok, manifest = prepare_pretrain_dataset(
        "synthetic",
        shard_dir=shard_dir,
        tokenizer_path=tok_path,
        vocab_size=360,
        max_docs=180,
        shard_tokens=2000,
    )
    assert tok.vocab_size <= 360
    assert manifest.total_train_tokens > 0
    assert manifest.total_val_tokens > 0
    assert manifest.total_train_bytes > manifest.total_train_tokens

    loaded = load_shard_manifest(shard_dir)
    assert loaded.tokenizer_fingerprint == tok.fingerprint()
    assert (tmp_path / "DATASET_CARD.md").exists()

    batcher_r0 = PackedShardBatcher(
        shard_dir, "train", batch_size=2, seq_len=16, rank=0, world_size=2, seed=7
    )
    batcher_r1 = PackedShardBatcher(
        shard_dir, "train", batch_size=2, seq_len=16, rank=1, world_size=2, seed=7
    )
    x0, y0 = next(batcher_r0.iter_batches(num_steps=1, shuffle=False))
    x1, y1 = next(batcher_r1.iter_batches(num_steps=1, shuffle=False))
    assert x0.shape == (2, 16)
    assert y0.shape == (2, 16)
    assert (x0[:, 1:] == y0[:, :-1]).all()
    assert not (x0 == x1).all() or not (y0 == y1).all()

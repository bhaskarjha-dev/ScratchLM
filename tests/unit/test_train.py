"""Unit tests for bits-per-byte evaluation, pre-training loop, debug guards, and ledger."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from scratchlm.data import prepare_pretrain_dataset
from scratchlm.model import LMConfig
from scratchlm.train import TrainingGuards, append_ledger_entry, compute_bpb
from scratchlm.train.ablation import verify_predictions_committed_before
from scratchlm.train.loop import PretrainConfig, run_pretrain

pytestmark = pytest.mark.unit


def test_compute_bpb_exact_formula() -> None:
    # ln(2) nats per byte == exactly 1.0 bit per byte.
    bpb = compute_bpb(total_loss_nats=100.0 * math.log(2.0), total_utf8_bytes=100)
    assert math.isclose(bpb, 1.0, rel_tol=1e-9)


def test_training_guards_detect_spike_nan_throughput_and_hang(tmp_path: Path) -> None:
    guards = TrainingGuards(spike_factor=2.0, throughput_drop_ratio=0.5, warmup_steps=5)
    for step in range(8):
        guards.observe_step(step=step, loss=3.0, grad_norm=1.0, tokens_per_sec=1000.0)

    spike_inc = guards.observe_step(step=8, loss=9.0, grad_norm=1.2, tokens_per_sec=980.0)
    assert any(i.kind == "loss_spike" for i in spike_inc)

    nan_inc = guards.observe_step(
        step=9, loss=float("nan"), grad_norm=float("inf"), tokens_per_sec=950.0, origin="induced"
    )
    assert any(i.kind == "nan_inf" and i.origin == "induced" for i in nan_inc)

    slow_inc = guards.observe_step(step=10, loss=3.0, grad_norm=1.0, tokens_per_sec=200.0)
    assert any(i.kind == "throughput_bottleneck" for i in slow_inc)

    hang_inc = guards.record_hang_incident(step=11, timeout_seconds=12.5, origin="induced")
    assert hang_inc.kind == "nccl_hang"

    steps_csv, inc_csv = guards.export_csv(tmp_path, prefix="unit")
    assert steps_csv.exists() and inc_csv.exists()


def test_ledger_entry_and_pretrain_smoke(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    entry = append_ledger_entry(
        run_id="smoke-1",
        stage="pretrain",
        arm="baseline",
        seed=42,
        hardware_key="rtx_3500_ada_12gb",
        measurement_kind="measured",
        gpu_hours=0.25,
        tokens_processed=10000,
        ledger_path=ledger,
        prices_path=Path("cost/prices.yaml"),
    )
    assert entry.cash_spent_inr == 0.0
    assert entry.list_cost_inr > 0.0
    rows = list(csv.DictReader(ledger.open("r", encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["measurement_kind"] == "measured"

    shard_dir = tmp_path / "shards"
    tok_path = tmp_path / "bpe.json"
    tok, _ = prepare_pretrain_dataset(
        "synthetic",
        shard_dir=shard_dir,
        tokenizer_path=tok_path,
        vocab_size=360,
        max_docs=140,
        shard_tokens=5000,
    )
    cfg = LMConfig.tiny(vocab_size=tok.vocab_size, sequence_len=24)
    pt_cfg = PretrainConfig(
        run_name="tiny-smoke",
        arm="baseline",
        seed=42,
        shard_dir=shard_dir,
        output_dir=tmp_path / "run",
        model_cfg=cfg,
        max_steps=4,
        micro_batch_size=2,
        grad_accum_steps=1,
        warmup_steps=1,
        eval_interval=2,
        eval_steps=2,
        precision="fp32",
        mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        ledger_path=tmp_path / "ledger.csv",
    )
    res = run_pretrain(pt_cfg, tok.token_byte_lengths(), stage_label="unit-smoke")
    assert math.isfinite(res.val_bpb) and res.val_bpb > 0.0
    assert Path(res.summary_path).exists()
    assert Path(res.checkpoint_dir, "model.safetensors").exists()


def test_ablation_prediction_gate_blocks_missing_doc(tmp_path: Path) -> None:
    ok, _ = verify_predictions_committed_before(tmp_path / "missing.md", require_git_commit=False)
    assert not ok

    pred = tmp_path / "ablations.md"
    pred.write_text(
        "# Predictions\n\nPrediction for no_rope, layernorm, and mha.\n", encoding="utf-8"
    )
    ok_uncommitted, _ = verify_predictions_committed_before(
        pred, repo_root=tmp_path, require_git_commit=False
    )
    assert ok_uncommitted

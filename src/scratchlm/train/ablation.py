"""Single-feature removal ablation runner with pre-committed prediction verification."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scratchlm.model.config import AblationArm, LMConfig
from scratchlm.train.ledger import detect_hardware_key
from scratchlm.train.loop import PretrainConfig, PretrainResult, run_pretrain


def git_last_commit_epoch(path: Path, repo_root: Path | None = None) -> int | None:
    """Return UNIX timestamp of latest git commit touching `path`, or None if uncommitted."""
    proc = subprocess.run(
        ["git", "log", "-n", "1", "--format=%ct", "--", str(path)],
        cwd=repo_root or Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    if proc.returncode == 0 and out.isdigit():
        return int(out)
    return None


def git_last_commit_sha(path: Path, repo_root: Path | None = None) -> str | None:
    """Return short commit SHA of latest commit touching `path`, or None."""
    proc = subprocess.run(
        ["git", "log", "-n", "1", "--format=%h", "--", str(path)],
        cwd=repo_root or Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and out else None


def verify_predictions_committed_before(
    predictions_path: Path,
    *,
    repo_root: Path | None = None,
    require_git_commit: bool = True,
) -> tuple[bool, str]:
    """Verify docs/ablations.md has written predictions and a git commit SHA when required."""
    if not predictions_path.exists():
        return False, f"Missing predictions file: {predictions_path}"
    text = predictions_path.read_text(encoding="utf-8")
    required_markers = ("no_rope", "layernorm", "mha", "Prediction")
    for marker in required_markers:
        if marker.lower() not in text.lower():
            return False, f"{predictions_path} missing required prediction marker: {marker!r}"
    sha = git_last_commit_sha(predictions_path, repo_root=repo_root)
    if require_git_commit and sha is None:
        return (
            False,
            f"{predictions_path} must be committed to git BEFORE running ablations.",
        )
    return True, sha or "uncommitted"


def _ci95(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, mean, mean
    std = float(np.std(arr, ddof=1))
    # t-critical approximation for small n (n=3 -> 4.303, n=5 -> 2.776, else 1.96).
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(arr), 1.96)
    half = t_crit * std / math.sqrt(len(arr))
    return mean, mean - half, mean + half


def run_ablation_suite(
    *,
    base_cfg: LMConfig,
    shard_dir: Path,
    token_byte_lengths: list[int],
    output_dir: Path,
    predictions_path: Path = Path("docs/ablations.md"),
    arms: tuple[AblationArm, ...] = ("baseline", "no_rope", "layernorm", "mha"),
    seeds: tuple[int, ...] = (42, 1337, 2026),
    max_steps: int = 400,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 4,
    learning_rate: float = 6e-4,
    eval_steps: int = 20,
    require_prediction_commit: bool = True,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute 3-seed single-feature removal ablations after verifying prior prediction commit."""
    ok, pred_ref = verify_predictions_committed_before(
        predictions_path,
        repo_root=repo_root,
        require_git_commit=require_prediction_commit,
    )
    if not ok:
        raise RuntimeError(pred_ref)

    pred_epoch = git_last_commit_epoch(predictions_path, repo_root=repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_runs: dict[str, list[PretrainResult]] = {}

    for arm in arms:
        arm_cfg = base_cfg.with_ablation(arm)
        arm_runs: list[PretrainResult] = []
        for seed in seeds:
            run_dir = output_dir / arm / f"seed_{seed}"
            pt_cfg = PretrainConfig(
                run_name=f"ablation-{arm}-s{seed}",
                arm=arm,
                seed=seed,
                shard_dir=shard_dir,
                output_dir=run_dir,
                model_cfg=arm_cfg,
                max_steps=max_steps,
                micro_batch_size=micro_batch_size,
                grad_accum_steps=grad_accum_steps,
                learning_rate=learning_rate,
                warmup_steps=max(10, max_steps // 10),
                eval_interval=max(20, max_steps // 4),
                eval_steps=eval_steps,
            )
            res = run_pretrain(pt_cfg, token_byte_lengths, stage_label="ablation")
            arm_runs.append(res)
        all_runs[arm] = arm_runs

    base_bpbs = [r.val_bpb for r in all_runs["baseline"]]
    base_mean = float(np.mean(base_bpbs))

    summary_arms: dict[str, Any] = {}
    for arm, runs in all_runs.items():
        bpbs = [r.val_bpb for r in runs]
        mean_bpb, ci_lo, ci_hi = _ci95(bpbs)
        deltas = [b - base_mean for b in bpbs]
        d_mean, d_lo, d_hi = _ci95(deltas)
        summary_arms[arm] = {
            "seeds": [r.seed for r in runs],
            "val_bpb_per_seed": bpbs,
            "val_bpb_mean": round(mean_bpb, 6),
            "val_bpb_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "delta_bpb_vs_baseline": round(d_mean, 6),
            "delta_bpb_ci95": [round(d_lo, 6), round(d_hi, 6)],
            "mean_tokens_per_sec": round(float(np.mean([r.tokens_per_sec for r in runs])), 2),
            "total_gpu_hours": round(sum(r.gpu_hours for r in runs), 6),
        }

    payload: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "run_epoch": int(datetime.now(UTC).timestamp()),
        "measurement_kind": "measured",
        "hardware": detect_hardware_key(),
        "prediction_doc": str(predictions_path),
        "prediction_commit_sha": pred_ref,
        "prediction_commit_epoch": pred_epoch,
        "arms": summary_arms,
    }
    (output_dir / "ablation_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return payload

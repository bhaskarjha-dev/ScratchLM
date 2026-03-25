"""Unified CLI entrypoints invoked by Makefile and direct `python -m scratchlm.tasks` calls."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import typer
import yaml  # pyrefly: ignore[untyped-import]

from scratchlm.data import prepare_pretrain_dataset
from scratchlm.distributed.hang_drill import run_hang_drill
from scratchlm.distributed.profiler import capture_nvidia_smi_topo
from scratchlm.eval import (
    build_evidence,
    evaluate_predictions_c2,
    run_all_checks,
)
from scratchlm.eval.holdout_bridge import (
    current_git_sha,
    generate_model_completions,
    write_c2_results,
)
from scratchlm.model import LMConfig
from scratchlm.model.planted_bugs import verify_all_model_invariants
from scratchlm.model.reference_nanochat import NanochatReferenceLM
from scratchlm.posttrain import DrGRPOConfig, SFTConfig, run_dr_grpo, run_sft, run_sft_control
from scratchlm.rl_env import ExtractionEnv
from scratchlm.rl_env.datasets import ensure_standalone_rl_splits, load_rl_split
from scratchlm.tokenizer import ByteLevelBPETokenizer
from scratchlm.train.ablation import run_ablation_suite
from scratchlm.train.guards import TrainingGuards
from scratchlm.train.ledger import detect_hardware_key
from scratchlm.train.loop import PretrainConfig, run_pretrain

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path.cwd()


def _run_subprocess(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


def _date_sha_dir(suite: str) -> Path:
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    sha = current_git_sha(ROOT)[:8]
    return ROOT / "results" / suite / f"{date_str}-{sha}"


def _load_yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


@app.command()
def test() -> None:
    """Run offline unit, property, planted-bug, reward-gaming, contract, and gloo tests."""
    _run_subprocess(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "unit or property or planted_bug or reward_gaming or distributed or contract or integration",
            "-q",
        ]
    )


@app.command()
def check(ci: bool = False) -> None:
    """Run Ruff, Pyrefly, offline tests, schema validation, and repository hygiene checks."""
    if not ci:
        _run_subprocess([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"])
        _run_subprocess(
            [sys.executable, "-m", "ruff", "format", "--check", "src", "tests", "scripts"]
        )
        _run_subprocess(["uv", "run", "--no-sync", "pyrefly", "check"])
        test()
    ok, errors = run_all_checks(ROOT, ci_mode=ci)
    if not ok:
        for err in errors:
            typer.echo(f"[CHECK FAIL] {err}", err=True)
        raise typer.Exit(code=1)
    typer.echo("[CHECK PASS] All repository hygiene, schema, and integrity gates passed.")


@app.command()
def data(
    profile: str = typer.Option("fineweb_edu", help="fineweb_edu | tinystories | synthetic"),
    max_docs: int = typer.Option(18000, help="Documents to stream for pre-training shards"),
    vocab_size: int = typer.Option(32768, help="Target clean-room BPE vocabulary size"),
) -> None:
    """Fetch/partition FineWeb-Edu or TinyStories shards with own BPE and verify RL splits."""
    ensure_standalone_rl_splits(ROOT / "data")
    shard_dir = ROOT / "data" / "shards" / profile
    tok_path = ROOT / "data" / "shards" / f"{profile}_bpe.json"
    tok, manifest = prepare_pretrain_dataset(
        profile,  # type: ignore[arg-type]
        shard_dir=shard_dir,
        tokenizer_path=tok_path,
        vocab_size=vocab_size,
        max_docs=max_docs,
        shard_tokens=2_000_000,
    )
    typer.echo(
        f"[DATA PASS] profile={profile} vocab={tok.vocab_size} "
        f"train_toks={manifest.total_train_tokens:,} val_toks={manifest.total_val_tokens:,}"
    )


@app.command()
def demo() -> None:
    """Run offline CPU end-to-end demo in < 5 minutes without GPUs or network."""
    demo_dir = ROOT / "results" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify planted-bug suite catches injected faults.
    clean_ok, _ = verify_all_model_invariants(bug=None)
    caught = [
        not verify_all_model_invariants(bug=b)[0]
        for b in ("broken_rope", "leaky_causal_mask", "unshifted_targets", "stale_kv_cache")
    ]
    if not clean_ok or not all(caught):
        raise RuntimeError("Planted-bug check failed during demo.")

    # 2. Prepare small offline shards and train 6 steps on CPU.
    shard_dir = demo_dir / "shards"
    tok_path = demo_dir / "bpe.json"
    tok, _ = prepare_pretrain_dataset(
        "synthetic",
        shard_dir=shard_dir,
        tokenizer_path=tok_path,
        vocab_size=360,
        max_docs=140,
        shard_tokens=5000,
    )
    cfg = LMConfig.tiny(vocab_size=tok.vocab_size, sequence_len=32)
    pt_res = run_pretrain(
        PretrainConfig(
            run_name="demo-cpu",
            arm="baseline",
            seed=42,
            shard_dir=shard_dir,
            output_dir=demo_dir / "pretrain",
            model_cfg=cfg,
            max_steps=6,
            micro_batch_size=2,
            grad_accum_steps=1,
            warmup_steps=1,
            eval_interval=3,
            eval_steps=2,
            precision="fp32",
            mlflow_uri=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
            ledger_path=None,
        ),
        tok.token_byte_lengths(),
        stage_label="demo",
    )

    # 3. Re-score 50 extraction cases offline and verify anti-gaming blocks.
    ensure_standalone_rl_splits(ROOT / "data")
    cases = load_rl_split("heldout", data_dir=ROOT / "data")[:50]
    env = ExtractionEnv(cases)
    gold_rewards = [env.score(c, c.target.model_dump_json()).reward for c in cases]
    empty_res = env.score(
        cases[0],
        cases[0].target.model_copy(update={"obligations": []}).model_dump_json(),
    )
    if empty_res.reward > 0.0:
        raise RuntimeError("Reward-gaming guard failed in demo.")

    # 4. Run offline guard drill telemetry export.
    guards = TrainingGuards(warmup_steps=3)
    for step in range(5):
        guards.observe_step(step=step, loss=2.5, grad_norm=0.8, tokens_per_sec=1000.0)
    guards.observe_step(step=5, loss=9.0, grad_norm=1.2, tokens_per_sec=950.0, origin="induced")
    guards.observe_step(
        step=6, loss=float("nan"), grad_norm=float("inf"), tokens_per_sec=900.0, origin="induced"
    )
    guards.observe_step(step=7, loss=2.4, grad_norm=0.8, tokens_per_sec=200.0, origin="induced")
    guards.record_hang_incident(step=8, timeout_seconds=1.5, origin="induced")
    guards.export_csv(demo_dir / "debug", prefix="demo")

    typer.echo(
        f"[DEMO PASS] val_bpb={pt_res.val_bpb:.4f}, 50-case gold_mean_reward={np.mean(gold_rewards):.3f}, "
        f"anti-gaming empty_reward={empty_res.reward:.2f}, planted_bugs_caught=4/4"
    )


@app.command("run-pretrain")
def run_pretrain_cmd(
    profile: str = typer.Option("fineweb_edu", help="fineweb_edu | tinystories | synthetic"),
    suite: str = typer.Option("bpb-match", help="Output suite directory under results/"),
    max_steps: int = typer.Option(240, help="Training steps per seed"),
    seeds: str = typer.Option("42,1337,2026", help="Comma-separated seeds"),
    seq_len: int = typer.Option(512, help="Sequence length"),
    micro_batch_size: int = typer.Option(4, help="Micro-batch size"),
    grad_accum_steps: int = typer.Option(2, help="Gradient accumulation steps"),
) -> None:
    """Train ScratchLM 12L and matched nanochat 12L reference on identical shards and compare BPB."""
    shard_dir = ROOT / "data" / "shards" / profile
    tok_path = ROOT / "data" / "shards" / f"{profile}_bpe.json"
    if not (shard_dir / "manifest.json").exists():
        data(
            profile=profile, max_docs=18000, vocab_size=32768 if profile == "fineweb_edu" else 8192
        )
    tok = ByteLevelBPETokenizer.load(tok_path)
    byte_lengths = tok.token_byte_lengths()
    cfg = LMConfig.nanochat_12l(vocab_size=tok.vocab_size, sequence_len=seq_len)

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    out_root = _date_sha_dir(suite)
    out_root.mkdir(parents=True, exist_ok=True)

    scratch_bpbs: list[float] = []
    ref_bpbs: list[float] = []
    total_hours = 0.0
    mlflow_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

    for seed in seed_list:
        s_res = run_pretrain(
            PretrainConfig(
                run_name=f"scratchlm-12l-{profile}-s{seed}",
                arm="scratchlm_12l",
                seed=seed,
                shard_dir=shard_dir,
                output_dir=out_root / f"scratch_s{seed}",
                model_cfg=cfg,
                max_steps=max_steps,
                micro_batch_size=micro_batch_size,
                grad_accum_steps=grad_accum_steps,
                warmup_steps=max(10, max_steps // 10),
                eval_interval=max(25, max_steps // 4),
                eval_steps=20,
                gradient_checkpointing=False,
                mlflow_uri=mlflow_uri,
            ),
            byte_lengths,
            stage_label="bpb-match",
        )
        scratch_bpbs.append(s_res.val_bpb)
        total_hours += s_res.gpu_hours

        torch.manual_seed(seed)
        ref_model = NanochatReferenceLM(cfg)
        r_res = run_pretrain(
            PretrainConfig(
                run_name=f"nanochat-ref-12l-{profile}-s{seed}",
                arm="nanochat_12l_ref",
                seed=seed,
                shard_dir=shard_dir,
                output_dir=out_root / f"ref_s{seed}",
                model_cfg=cfg,
                max_steps=max_steps,
                micro_batch_size=micro_batch_size,
                grad_accum_steps=grad_accum_steps,
                warmup_steps=max(10, max_steps // 10),
                eval_interval=max(25, max_steps // 4),
                eval_steps=20,
                mlflow_uri=mlflow_uri,
                is_reference_arm=True,
            ),
            byte_lengths,
            model_override=ref_model,
            stage_label="bpb-match-ref",
        )
        ref_bpbs.append(r_res.val_bpb)
        total_hours += r_res.gpu_hours
        del ref_model
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    deltas = [s - r for s, r in zip(scratch_bpbs, ref_bpbs, strict=True)]
    mean_delta = float(np.mean(deltas))
    std_delta = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    half = (4.303 if len(deltas) == 3 else 1.96) * std_delta / math.sqrt(max(1, len(deltas)))

    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "commit_sha": current_git_sha(ROOT),
        "measurement_kind": "measured",
        "hardware": detect_hardware_key(),
        "dataset_profile": profile,
        "n_seeds": len(seed_list),
        "seeds": seed_list,
        "scratch_bpb_per_seed": scratch_bpbs,
        "ref_bpb_per_seed": ref_bpbs,
        "scratch_bpb_mean": round(float(np.mean(scratch_bpbs)), 6),
        "ref_bpb_mean": round(float(np.mean(ref_bpbs)), 6),
        "bpb_delta": round(mean_delta, 6),
        "bpb_delta_ci95": [round(mean_delta - half, 6), round(mean_delta + half, 6)],
        "total_gpu_hours": round(total_hours, 6),
        "model_config": cfg.to_dict(),
    }
    (out_root / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    typer.echo(
        f"[PRETRAIN PASS] ScratchLM={payload['scratch_bpb_mean']:.4f} bpb vs "
        f"nanochat_ref={payload['ref_bpb_mean']:.4f} bpb (delta={mean_delta:+.4f})"
    )


@app.command("run-ablation")
def run_ablation_cmd(
    profile: str = typer.Option("fineweb_edu"),
    max_steps: int = typer.Option(160),
    seq_len: int = typer.Option(512),
    micro_batch_size: int = typer.Option(4),
    grad_accum_steps: int = typer.Option(2),
    allow_uncommitted_predictions: bool = typer.Option(False),
) -> None:
    """Run 3-seed single-feature removal ablations after verifying pre-committed predictions."""
    shard_dir = ROOT / "data" / "shards" / profile
    tok_path = ROOT / "data" / "shards" / f"{profile}_bpe.json"
    tok = ByteLevelBPETokenizer.load(tok_path)
    cfg = LMConfig.nanochat_12l(vocab_size=tok.vocab_size, sequence_len=seq_len)
    out_dir = _date_sha_dir("ablations")
    res = run_ablation_suite(
        base_cfg=cfg,
        shard_dir=shard_dir,
        token_byte_lengths=tok.token_byte_lengths(),
        output_dir=out_dir,
        predictions_path=ROOT / "docs" / "ablations.md",
        max_steps=max_steps,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        eval_steps=20,
        require_prediction_commit=not allow_uncommitted_predictions,
        repo_root=ROOT,
    )
    typer.echo(
        f"[ABLATION PASS] Wrote {out_dir / 'ablation_summary.json'} ({len(res['arms'])} arms)"
    )


@app.command("run-scale")
def run_scale_cmd() -> None:
    """Capture topology and run local collective hang drill + check Kaggle scaling imports."""
    out_dir = _date_sha_dir("scaling")
    out_dir.mkdir(parents=True, exist_ok=True)
    topo = capture_nvidia_smi_topo()
    hang = run_hang_drill(rank=0, world_size=1, out_dir=ROOT / "results" / "debug" / "hang_drill")
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "measurement_kind": "measured",
        "hardware": detect_hardware_key(),
        "note": "Local single-host topology and induced hang drill; 2-GPU nccl DDPx3 + FSDP2 runs execute on Kaggle 2x T4 via scripts/kaggle_distributed.py.",
        "nvidia_smi_topo": topo,
        "hang_drill": hang,
    }
    (out_dir / "local_probe.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    typer.echo(f"[SCALE PROBE] Wrote {out_dir / 'local_probe.json'}")


@app.command("run-sft")
def run_sft_cmd(
    max_steps: int = typer.Option(45),
    batch_size: int = typer.Option(2),
    grad_accum_steps: int = typer.Option(4),
) -> None:
    """Run raw PyTorch SFT on Qwen3-0.6B using Bakeoff RL train split."""
    pt_cfg = _load_yaml(ROOT / "configs" / "posttrain.yaml")
    train_cases = load_rl_split("train", data_dir=ROOT / "data")[:60]
    out_dir = ROOT / "checkpoints" / "posttrain" / "sft"
    res = run_sft(
        SFTConfig(
            model_id=str(pt_cfg["model"]["hf_repo"]),
            revision=str(pt_cfg["model"]["revision"]),
            output_dir=out_dir,
            arm_name="sft",
            seed=42,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            max_steps=max_steps,
            max_seq_len=int(pt_cfg["sft"].get("max_seq_len", 1280)),
            learning_rate=float(pt_cfg["sft"]["learning_rate"]),
            use_lora=bool(pt_cfg["sft"].get("lora_enabled", True)),
            lora_r=int(pt_cfg["sft"].get("lora_r", 16)),
            lora_alpha=int(pt_cfg["sft"].get("lora_alpha", 32)),
            mlflow_uri=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
        ),
        train_cases,
    )
    typer.echo(
        f"[SFT PASS] steps={res.steps} final_loss={res.final_loss:.4f} gpu_hours={res.gpu_hours:.5f}"
    )


@app.command("run-grpo")
def run_grpo_cmd(
    max_steps: int = typer.Option(24),
    seeds: str = typer.Option("42,1337,2026"),
    group_size: int = typer.Option(4),
) -> None:
    """Run 3-seed hand-written PyTorch Dr. GRPO on Qwen3-0.6B against ExtractionEnv."""
    pt_cfg = _load_yaml(ROOT / "configs" / "posttrain.yaml")
    sft_ckpt = ROOT / "checkpoints" / "posttrain" / "sft" / "checkpoint"
    if not sft_ckpt.exists():
        raise FileNotFoundError(f"Run `run-sft` first; missing {sft_ckpt}")

    train_cases = load_rl_split("train", data_dir=ROOT / "data")[60:] + load_rl_split(
        "dev", data_dir=ROOT / "data"
    )
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    for seed in seed_list:
        out_dir = ROOT / "checkpoints" / "posttrain" / f"dr_grpo_s{seed}"
        res = run_dr_grpo(
            DrGRPOConfig(
                sft_checkpoint_dir=str(sft_ckpt),
                output_dir=out_dir,
                seed=seed,
                group_size=group_size,
                prompts_per_step=int(pt_cfg["dr_grpo"]["prompts_per_step"]),
                micro_batch_size=int(pt_cfg["dr_grpo"].get("micro_batch_size", 2)),
                max_steps=max_steps,
                max_prompt_len=int(pt_cfg["model"]["max_prompt_len"]),
                max_completion_len=int(pt_cfg["model"]["max_completion_len"]),
                learning_rate=float(pt_cfg["dr_grpo"]["learning_rate"]),
                kl_beta=float(pt_cfg["dr_grpo"]["kl_beta"]),
                clip_eps=float(pt_cfg["dr_grpo"]["clip_eps"]),
                temperature=float(pt_cfg["dr_grpo"]["temperature"]),
                top_p=float(pt_cfg["dr_grpo"]["top_p"]),
                mlflow_uri=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
            ),
            train_cases,
        )
        typer.echo(
            f"[DR.GRPO s={seed}] reward {res.mean_reward_start:.3f} -> {res.mean_reward_end:.3f} "
            f"gpu_h={res.gpu_hours:.5f} grad_tok={res.gradient_tokens:,}"
        )


@app.command("run-sft-control")
def run_sft_control_cmd(seeds: str = typer.Option("42,1337,2026")) -> None:
    """Run 3-seed same-compute SFT control matched to Dr. GRPO GPU-hours & gradient tokens."""
    sft_ckpt = ROOT / "checkpoints" / "posttrain" / "sft" / "checkpoint"
    if not sft_ckpt.exists():
        raise FileNotFoundError(f"Run `run-sft` first; missing {sft_ckpt}")

    train_cases = load_rl_split("train", data_dir=ROOT / "data")[60:] + load_rl_split(
        "dev", data_dir=ROOT / "data"
    )
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    for seed in seed_list:
        grpo_summary_path = ROOT / "checkpoints" / "posttrain" / f"dr_grpo_s{seed}" / "summary.json"
        if not grpo_summary_path.exists():
            raise FileNotFoundError(f"Run `run-grpo` first; missing {grpo_summary_path}")
        grpo_meta = json.loads(grpo_summary_path.read_text(encoding="utf-8"))
        target_hours = float(grpo_meta["gpu_hours"])
        target_tokens = int(grpo_meta["gradient_tokens"])

        out_dir = ROOT / "checkpoints" / "posttrain" / f"sft_control_s{seed}"
        res = run_sft_control(
            sft_checkpoint_dir=str(sft_ckpt),
            output_dir=out_dir,
            train_cases=train_cases,
            seed=seed,
            target_gpu_hours=target_hours,
            target_gradient_tokens=target_tokens,
            mlflow_uri=f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
        )
        typer.echo(
            f"[SFT-CTRL s={seed}] steps={res.steps} gpu_h={res.gpu_hours:.5f} "
            f"grad_tok={res.gradient_tokens:,} (target {target_tokens:,})"
        )


@app.command()
def eval(split: str = typer.Option("heldout", help="heldout | dev | smoke")) -> None:
    """Evaluate Base, SFT, 3-seed Dr. GRPO, and 3-seed same-compute SFT control via Holdout C2."""
    pt_cfg = _load_yaml(ROOT / "configs" / "posttrain.yaml")
    cases = load_rl_split(split, data_dir=ROOT / "data")  # type: ignore[arg-type]

    arm_completions: dict[str, dict[int, list[str]]] = {}
    base_comps, base_params = generate_model_completions(
        str(pt_cfg["model"]["hf_repo"]),
        cases,
        revision=str(pt_cfg["model"]["revision"]),
        max_new_tokens=int(pt_cfg["model"]["max_completion_len"]),
    )
    arm_completions["base"] = {42: base_comps}

    sft_ckpt = ROOT / "checkpoints" / "posttrain" / "sft" / "checkpoint"
    sft_comps, _ = generate_model_completions(
        sft_ckpt,
        cases,
        max_new_tokens=int(pt_cfg["model"]["max_completion_len"]),
    )
    arm_completions["sft"] = {42: sft_comps}

    seeds = [int(s) for s in pt_cfg["dr_grpo"]["seeds"]]
    arm_completions["sft_plus_grpo"] = {}
    arm_completions["sft_same_compute_control"] = {}
    total_gpu_hours = 0.0

    sft_sum = ROOT / "checkpoints" / "posttrain" / "sft" / "summary.json"
    if sft_sum.exists():
        total_gpu_hours += float(json.loads(sft_sum.read_text(encoding="utf-8"))["gpu_hours"])

    for seed in seeds:
        grpo_dir = ROOT / "checkpoints" / "posttrain" / f"dr_grpo_s{seed}"
        ctrl_dir = ROOT / "checkpoints" / "posttrain" / f"sft_control_s{seed}"
        grpo_comps, _ = generate_model_completions(
            grpo_dir / "checkpoint",
            cases,
            max_new_tokens=int(pt_cfg["model"]["max_completion_len"]),
        )
        ctrl_comps, _ = generate_model_completions(
            ctrl_dir / "checkpoint",
            cases,
            max_new_tokens=int(pt_cfg["model"]["max_completion_len"]),
        )
        arm_completions["sft_plus_grpo"][seed] = grpo_comps
        arm_completions["sft_same_compute_control"][seed] = ctrl_comps
        total_gpu_hours += float(
            json.loads((grpo_dir / "summary.json").read_text(encoding="utf-8"))["gpu_hours"]
        )
        total_gpu_hours += float(
            json.loads((ctrl_dir / "summary.json").read_text(encoding="utf-8"))["gpu_hours"]
        )

    c2 = evaluate_predictions_c2(
        suite=f"bakeoff-extraction-{split}",
        cases=cases,
        arm_completions_by_seed=arm_completions,
        models_meta={
            "hf_repo": pt_cfg["model"]["hf_repo"],
            "revision": pt_cfg["model"]["revision"],
            "param_count": base_params,
            "enable_thinking": False,
        },
        environment_meta={
            "hardware": detect_hardware_key(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        compute_meta={
            "gpu_model": detect_hardware_key(),
            "gpu_hours": round(total_gpu_hours, 6),
            "cash_spent_inr": 0.0,
        },
        resamples=int(pt_cfg["eval"]["bootstrap_resamples"]),
        seed=int(pt_cfg["eval"]["seed"]),
    )
    out_path = _date_sha_dir("posttrain") / "results.json"
    write_c2_results(c2, out_path)
    typer.echo(f"[EVAL PASS] Wrote C2 posttrain evaluation to {out_path}")


@app.command()
def evidence() -> None:
    """Build deterministic C8 evidence.json, plots, and README evidence table."""
    report = build_evidence(ROOT)
    typer.echo(f"[EVIDENCE PASS] Generated evidence.json with {len(report['rows'])} rows.")


@app.command()
def clean() -> None:
    """Remove ephemeral demo/test artifacts while preserving committed results."""
    demo_dir = ROOT / "results" / "demo"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    typer.echo("[CLEAN PASS] Removed results/demo.")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

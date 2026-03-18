"""Contract C8 evidence.json generator and README table synchronization."""

from __future__ import annotations

import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema  # pyrefly: ignore[untyped-import]

from scratchlm.eval.holdout_bridge import current_git_sha
from scratchlm.eval.plots import generate_all_plots


def _sum_ledger_gpu_hours(root: Path, stage_filter: set[str] | None = None) -> tuple[float, float]:
    ledger_path = root / "cost" / "ledger.csv"
    if not ledger_path.exists():
        return 0.0, 0.0
    total_hours = 0.0
    total_cost_inr = 0.0
    with ledger_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if stage_filter and row.get("stage") not in stage_filter:
                continue
            total_hours += float(row.get("gpu_hours") or 0.0)
            total_cost_inr += float(row.get("list_cost_inr") or 0.0)
    return round(total_hours, 6), round(total_cost_inr, 4)


def _latest_file(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.glob(pattern))
    return matches[-1] if matches else None


def build_evidence(root: Path) -> dict[str, Any]:
    """Build C8-compliant evidence.json from committed results/ artifacts and cost/ledger.csv."""
    commit = current_git_sha(root)
    now_iso = datetime.now(UTC).isoformat()
    date_str = now_iso[:10]
    rows: list[dict[str, Any]] = []

    # 1. Pretrain BPB match against nanochat 12L.
    bpb_file = _latest_file(root, "results/bpb-match/*/results.json")
    if bpb_file:
        bpb = json.loads(bpb_file.read_text(encoding="utf-8"))
        bpb_delta = float(bpb.get("bpb_delta", 0.0))
        rows.append(
            {
                "id": "nanochat-12l-bpb-parity",
                "claim": "ScratchLM 12L matches nanochat 12L reference on validation bits per byte",
                "kind": "comparison",
                "metric": "val_bpb_delta (ScratchLM - ref)",
                "value": f"{bpb_delta:+.4f} (ScratchLM {bpb.get('scratch_bpb_mean', 0):.4f} vs ref {bpb.get('ref_bpb_mean', 0):.4f})",
                "ci_low": bpb.get("bpb_delta_ci95", [None, None])[0],
                "ci_high": bpb.get("bpb_delta_ci95", [None, None])[1],
                "n": int(bpb.get("n_seeds", 3)),
                "method": "Matched uint16 shards; 3-seed validation BPB delta",
                "label": str(bpb.get("measurement_kind", "measured")),
                "gpu_hours": float(bpb.get("total_gpu_hours", 0.0)),
                "level": "V1",
                "command": "make run-pretrain && make evidence",
                "repro_minutes": round(float(bpb.get("total_gpu_hours", 0.0)) * 60.0, 2),
                "repro_cost_inr": 0.0,
                "date": str(bpb.get("timestamp", now_iso))[:10],
                "commit": commit,
                "model_or_hardware": str(bpb.get("hardware", "rtx_3500_ada_12gb")),
                "results_path": bpb_file.relative_to(root).as_posix(),
            }
        )

    # 2. Single-feature removal ablations (3 seeds + prior written predictions).
    ablation_file = _latest_file(root, "results/ablations/*/ablation_summary.json")
    if ablation_file:
        abl = json.loads(ablation_file.read_text(encoding="utf-8"))
        arms = abl.get("arms", {})
        deltas_summary = "; ".join(
            f"{k}: {v['delta_bpb_vs_baseline']:+.4f}" for k, v in arms.items() if k != "baseline"
        )
        total_abl_hrs = sum(float(v.get("total_gpu_hours", 0.0)) for v in arms.values())
        rows.append(
            {
                "id": "feature-removal-ablations",
                "claim": "3-seed single-feature removal ablations with prior committed predictions",
                "kind": "comparison",
                "metric": "delta_val_bpb vs baseline",
                "value": deltas_summary or "pending",
                "ci_low": None,
                "ci_high": None,
                "n": 3,
                "method": f"Prior predictions at {abl.get('prediction_commit_sha', 'head')}; 3 seeds/arm",
                "label": str(abl.get("measurement_kind", "measured")),
                "gpu_hours": round(total_abl_hrs, 6),
                "level": "V1",
                "command": "make run-ablation && make evidence",
                "repro_minutes": round(total_abl_hrs * 60.0, 2),
                "repro_cost_inr": 0.0,
                "date": str(abl.get("timestamp", now_iso))[:10],
                "commit": commit,
                "model_or_hardware": str(abl.get("hardware", "rtx_3500_ada_12gb")),
                "results_path": ablation_file.relative_to(root).as_posix(),
            }
        )

    # 3. Distributed scaling (2-GPU DDP + 1 FSDP2) if scaling results exist.
    scale_file = _latest_file(root, "results/scaling/*/results.json")
    if scale_file:
        sc = json.loads(scale_file.read_text(encoding="utf-8"))
        ddp_tps = float(sc.get("ddp_summary", {}).get("tokens_per_sec_mean", 0.0))
        fsdp_tps = float(sc.get("fsdp2_run", {}).get("tokens_per_sec", 0.0))
        rows.append(
            {
                "id": "distributed-ddp-fsdp2-scaling",
                "claim": "2-GPU DDP phase breakdown alongside 1 FSDP2 sharding-cost run",
                "kind": "latency",
                "metric": "tokens_per_sec (DDP x3 vs FSDP2)",
                "value": f"DDP {ddp_tps:.1f} tok/s vs FSDP2 {fsdp_tps:.1f} tok/s",
                "ci_low": None,
                "ci_high": None,
                "n": len(sc.get("ddp_repeats", [])),
                "method": f"{sc.get('backend', 'nccl')} 2-GPU phase profiler",
                "label": str(sc.get("measurement_kind", "measured")),
                "gpu_hours": float(sc.get("gpu_hours", 0.0)),
                "level": "V1",
                "command": "make run-scale && make evidence",
                "repro_minutes": round(float(sc.get("gpu_hours", 0.0)) * 60.0, 2),
                "repro_cost_inr": 0.0,
                "date": str(sc.get("timestamp", now_iso))[:10],
                "commit": commit,
                "model_or_hardware": str(sc.get("hardware", "kaggle_2x_t4")),
                "results_path": scale_file.relative_to(root).as_posix(),
            }
        )

    # 4. Post-training Qwen3-0.6B (Base, SFT, Dr. GRPO, SFT-control) on Holdout C2.
    post_file = _latest_file(root, "results/posttrain/*/results.json")
    if post_file:
        pt = json.loads(post_file.read_text(encoding="utf-8"))
        comp = pt.get("comparison", {})
        arm_str = "; ".join(
            f"{k}={comp[k]['exact_match_accuracy']:.3f}"
            for k in ("base", "sft", "sft_same_compute_control", "sft_plus_grpo")
            if k in comp
        )
        grpo_ci = comp.get("sft_plus_grpo", {}).get("exact_match_accuracy_ci95", [None, None])
        pt_hours = float((pt.get("compute") or {}).get("gpu_hours", 0.0))
        rows.append(
            {
                "id": "qwen3-0-6b-dr-grpo-vs-controls",
                "claim": "Qwen3-0.6B SFT + Dr. GRPO vs Base, SFT, and same-compute SFT control",
                "kind": "comparison",
                "metric": "heldout_exact_match_accuracy",
                "value": arm_str or "pending",
                "ci_low": grpo_ci[0],
                "ci_high": grpo_ci[1],
                "n": int((pt.get("metrics") or [{}])[0].get("n", 100)),
                "method": "10k paired bootstrap + per-seed exact McNemar",
                "label": str(pt.get("measurement_kind", "measured")),
                "gpu_hours": pt_hours,
                "level": "V1",
                "command": "make eval && make evidence",
                "repro_minutes": round(pt_hours * 60.0, 2),
                "repro_cost_inr": 0.0,
                "date": str(pt.get("timestamp", now_iso))[:10],
                "commit": commit,
                "model_or_hardware": "Qwen/Qwen3-0.6B on rtx_3500_ada_12gb",
                "results_path": post_file.relative_to(root).as_posix(),
            }
        )

    # 5. Compute ledger summary row (always measured from cost/ledger.csv).
    total_gpu_hours, total_list_inr = _sum_ledger_gpu_hours(root)
    rows.append(
        {
            "id": "compute-ledger-total",
            "claim": "Cumulative logged GPU-hours across local 12 GB Ada and free notebooks (0 INR cash spend)",
            "kind": "cost",
            "metric": "total_gpu_hours / list_cost_inr",
            "value": f"{total_gpu_hours:.4f} h (list eq. INR {total_list_inr:.2f}, cash INR 0.0)",
            "ci_low": None,
            "ci_high": None,
            "n": max(1, len(rows)),
            "method": "Deterministic ledger summation against cost/prices.yaml",
            "label": "measured",
            "gpu_hours": total_gpu_hours,
            "level": "V1",
            "command": "make evidence",
            "repro_minutes": 0.5,
            "repro_cost_inr": 0.0,
            "date": date_str,
            "commit": commit,
            "model_or_hardware": "rtx_3500_ada_12gb + free_notebooks",
            "results_path": "cost/ledger.csv",
        }
    )

    report = {
        "schema_version": "1.0.0",
        "project": "scratchlm",
        "repository": "https://github.com/bhaskarjha-dev/scratchlm",
        "generated_at": now_iso,
        "commit_sha": commit,
        "ci_run_url": None,
        "rows": rows,
    }
    schema = json.loads(
        (root / "contracts" / "c8_evidence.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=report, schema=schema)

    (root / "evidence.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    generate_all_plots(root)
    _render_readme_evidence_table(root, report)
    return report


def _render_readme_evidence_table(root: Path, report: dict[str, Any]) -> None:
    readme_path = root / "README.md"
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    header = "| Claim | Metric | Value [95% CI] | n | Type | Command | Date | Commit | Model / Hardware |\n|---|---|---|---|---|---|---|---|---|"
    lines = [header]
    for r in report["rows"]:
        ci_txt = (
            f" [{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            if r.get("ci_low") is not None and r.get("ci_high") is not None
            else ""
        )
        lines.append(
            f"| {r['claim']} | {r['metric']} | {r['value']}{ci_txt} | {r['n']} | "
            f"{r['label']} ({r['gpu_hours']:.4f}h) | `{r['command']}` | {r['date']} | `{r['commit']}` | {r['model_or_hardware']} |"
        )
    new_table = "\n".join(lines)
    pattern = re.compile(
        r"(\| Claim \| Metric \|.*?)(?=\n\n## )",
        re.DOTALL,
    )
    if pattern.search(text):
        updated = pattern.sub(new_table, text, count=1)
        readme_path.write_text(updated, encoding="utf-8")

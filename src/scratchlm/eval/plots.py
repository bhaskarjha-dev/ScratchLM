"""Deterministic figure generators from committed results artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_all_plots(root: Path) -> list[Path]:
    """Generate PNG summary figures under docs/figures/ from committed results/."""
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Ablation bar chart if ablation results exist.
    ablation_files = sorted((root / "results" / "ablations").glob("*/ablation_summary.json"))
    if ablation_files:
        data = json.loads(ablation_files[-1].read_text(encoding="utf-8"))
        arms = data.get("arms", {})
        if arms:
            names = list(arms.keys())
            means = [float(arms[k]["val_bpb_mean"]) for k in names]
            ci_lo = [float(arms[k]["val_bpb_ci95"][0]) for k in names]
            ci_hi = [float(arms[k]["val_bpb_ci95"][1]) for k in names]
            yerr = np.array(
                [[m - lo, hi - m] for m, lo, hi in zip(means, ci_lo, ci_hi, strict=True)]
            ).T

            fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
            x = np.arange(len(names))
            ax.bar(
                x,
                means,
                yerr=yerr,
                capsize=5,
                color=["#2563eb", "#dc2626", "#ea580c", "#0d9488"][: len(names)],
            )
            ax.set_xticks(x)
            ax.set_xticklabels(names)
            ax.set_ylabel("Validation Bits Per Byte (lower is better)")
            ax.set_title("Single-Feature Removal Ablations (3 Seeds, 95% CI)")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()
            out_p = fig_dir / "ablation_bpb.png"
            fig.savefig(out_p)
            plt.close(fig)
            generated.append(out_p)

    # 2. Post-training comparison chart if posttrain results exist.
    post_files = sorted((root / "results" / "posttrain").glob("*/results.json"))
    if post_files:
        data = json.loads(post_files[-1].read_text(encoding="utf-8"))
        comp = data.get("comparison", {})
        if comp:
            order = [
                k for k in ("base", "sft", "sft_same_compute_control", "sft_plus_grpo") if k in comp
            ]
            if order:
                f1s = [float(comp[k]["obligation_record_f1"]) for k in order]
                f1_lo = [float(comp[k]["obligation_record_f1_ci95"][0]) for k in order]
                f1_hi = [float(comp[k]["obligation_record_f1_ci95"][1]) for k in order]
                yerr = np.array(
                    [[m - lo, hi - m] for m, lo, hi in zip(f1s, f1_lo, f1_hi, strict=True)]
                ).T

                fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
                x = np.arange(len(order))
                ax.bar(
                    x,
                    f1s,
                    yerr=yerr,
                    capsize=5,
                    color=["#64748b", "#0284c7", "#d97706", "#16a34a"][: len(order)],
                )
                ax.set_xticks(x)
                ax.set_xticklabels(order)
                ax.set_ylim(0.0, 1.05)
                ax.set_ylabel("Held-Out Obligation Record F1")
                ax.set_title("Qwen3-0.6B Regulatory Extraction Post-Training (95% Bootstrap CI)")
                ax.grid(axis="y", linestyle="--", alpha=0.4)
                fig.tight_layout()
                out_p = fig_dir / "posttrain_comparison.png"
                fig.savefig(out_p)
                plt.close(fig)
                generated.append(out_p)

    return generated

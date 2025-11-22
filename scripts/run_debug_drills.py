"""Run induced PyTorch failure drills (`loss_spike`, `nan_inf`) and export CSV telemetry."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from scratchlm.model.config import LMConfig
from scratchlm.model.transformer import ScratchLM
from scratchlm.train.guards import TrainingGuards


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "debug" / "drills"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    cfg = LMConfig(
        vocab_size=256,
        sequence_len=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=128,
        head_dim=32,
        mlp_type="relu2",
        norm_type="rmsnorm",
        learnable_norm=False,
        use_rope=True,
        qk_norm=True,
    )
    model = ScratchLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    guards = TrainingGuards(spike_factor=2.5, throughput_drop_ratio=0.65, warmup_steps=5)

    for step in range(1, 31):
        t0 = time.perf_counter()
        if step <= 25:
            # Structured sequence lets baseline cross-entropy converge below ~1.0 cleanly.
            x = (
                torch.arange(cfg.sequence_len, device=device).unsqueeze(0).repeat(4, 1)
                % cfg.vocab_size
            )
        else:
            x = torch.randint(0, cfg.vocab_size, (4, cfg.sequence_len), device=device)
        y = torch.roll(x, shifts=-1, dims=1)

        if step == 26:
            # Induced LR shock: unclipped high LR step drives genuine loss_spike on next batch.
            for pg in optimizer.param_groups:
                pg["lr"] = 0.25
        elif step == 27:
            # Recover LR back to baseline.
            for pg in optimizer.param_groups:
                pg["lr"] = 5e-4

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        if step == 29:
            # Induced fp16 overflow / NaN loss before optimizer step.
            loss = (logits.sum() * 0.0) + float("nan")
            grad_norm = float("inf")
            elapsed = max(1e-5, time.perf_counter() - t0)
            tps = float(x.numel()) / elapsed
            guards.observe_step(
                step=step,
                loss=float(loss.item()),
                grad_norm=grad_norm,
                tokens_per_sec=tps,
                origin="induced",
            )
            optimizer.zero_grad(set_to_none=True)
            continue

        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        loss.backward()
        grad_norm_val = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        elapsed = max(1e-5, time.perf_counter() - t0)
        tps = float(x.numel()) / elapsed
        loss_val = float(loss.item())
        guards.observe_step(
            step=step,
            loss=loss_val if math.isfinite(loss_val) else float("nan"),
            grad_norm=grad_norm_val,
            tokens_per_sec=tps,
            origin="induced" if step in (26, 27) else "measured",
        )

    steps_csv, incidents_csv = guards.export_csv(out_dir, prefix="drills")
    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": str(device),
        "total_steps": len(guards.step_history),
        "incidents": [inc.__dict__ for inc in guards.incidents],
        "steps_csv": steps_csv.relative_to(root).as_posix(),
        "incidents_csv": incidents_csv.relative_to(root).as_posix(),
    }
    (out_dir / "drills_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(f"Wrote {len(guards.incidents)} drill incidents to {incidents_csv}")


if __name__ == "__main__":
    main()

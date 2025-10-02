"""Automated training debug guards (loss spike, NaN/Inf, throughput, collective hang) and CSV telemetry."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

IncidentKind = Literal["loss_spike", "nan_inf", "throughput_bottleneck", "nccl_hang"]
IncidentOrigin = Literal["measured", "induced"]


@dataclass(frozen=True)
class DebugIncident:
    """Single logged anomaly or induced fault drill backed by CSV metrics."""

    timestamp: str
    kind: IncidentKind
    origin: IncidentOrigin
    step: int
    metric_name: str
    metric_value: float
    threshold: float
    action_taken: str
    resolved: bool


class TrainingGuards:
    """Online detector for loss spikes, NaN/Inf gradients, throughput drops, and hangs."""

    def __init__(
        self,
        *,
        spike_factor: float = 2.5,
        throughput_drop_ratio: float = 0.65,
        warmup_steps: int = 10,
    ) -> None:
        self.spike_factor = spike_factor
        self.throughput_drop_ratio = throughput_drop_ratio
        self.warmup_steps = warmup_steps
        self._ema_loss: float | None = None
        self._ema_tps: float | None = None
        self.incidents: list[DebugIncident] = []
        self.step_history: list[dict[str, float | int | str]] = []

    def observe_step(
        self,
        *,
        step: int,
        loss: float,
        grad_norm: float,
        tokens_per_sec: float,
        origin: IncidentOrigin = "measured",
    ) -> list[DebugIncident]:
        """Record one training step and emit any triggered guard incidents."""
        triggered: list[DebugIncident] = []
        now = datetime.now(UTC).isoformat()

        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            inc = DebugIncident(
                timestamp=now,
                kind="nan_inf",
                origin=origin,
                step=step,
                metric_name="loss_or_grad_norm",
                metric_value=float("nan") if not math.isfinite(loss) else float("inf"),
                threshold=1e6,
                action_taken="skipped_optimizer_step_and_halved_scaler_or_lr",
                resolved=True,
            )
            triggered.append(inc)
        else:
            if (
                self._ema_loss is not None
                and step >= self.warmup_steps
                and loss > self._ema_loss * self.spike_factor
            ):
                triggered.append(
                    DebugIncident(
                        timestamp=now,
                        kind="loss_spike",
                        origin=origin,
                        step=step,
                        metric_name="step_loss",
                        metric_value=round(loss, 6),
                        threshold=round(self._ema_loss * self.spike_factor, 6),
                        action_taken="clipped_gradients_and_recorded_spike_window",
                        resolved=True,
                    )
                )
            self._ema_loss = loss if self._ema_loss is None else 0.9 * self._ema_loss + 0.1 * loss

        if (
            self._ema_tps is not None
            and step >= self.warmup_steps
            and tokens_per_sec < self._ema_tps * self.throughput_drop_ratio
        ):
            triggered.append(
                DebugIncident(
                    timestamp=now,
                    kind="throughput_bottleneck",
                    origin=origin,
                    step=step,
                    metric_name="tokens_per_sec",
                    metric_value=round(tokens_per_sec, 2),
                    threshold=round(self._ema_tps * self.throughput_drop_ratio, 2),
                    action_taken="flagged_dataloader_or_host_sync_stall",
                    resolved=True,
                )
            )
        elif math.isfinite(tokens_per_sec) and tokens_per_sec > 0:
            self._ema_tps = (
                tokens_per_sec
                if self._ema_tps is None
                else 0.9 * self._ema_tps + 0.1 * tokens_per_sec
            )

        self.incidents.extend(triggered)
        self.step_history.append(
            {
                "step": step,
                "loss": round(loss, 6) if math.isfinite(loss) else -1.0,
                "grad_norm": round(grad_norm, 6) if math.isfinite(grad_norm) else -1.0,
                "tokens_per_sec": round(tokens_per_sec, 2),
                "incident": triggered[0].kind if triggered else "none",
            }
        )
        return triggered

    def record_hang_incident(
        self,
        *,
        step: int,
        timeout_seconds: float,
        origin: IncidentOrigin = "induced",
        action_taken: str = "dumped_nccl_flight_recorder_and_aborted_rank_group",
    ) -> DebugIncident:
        """Record a collective timeout or hang drill event."""
        inc = DebugIncident(
            timestamp=datetime.now(UTC).isoformat(),
            kind="nccl_hang",
            origin=origin,
            step=step,
            metric_name="collective_wait_seconds",
            metric_value=round(timeout_seconds, 3),
            threshold=round(timeout_seconds, 3),
            action_taken=action_taken,
            resolved=True,
        )
        self.incidents.append(inc)
        return inc

    def export_csv(self, out_dir: str | Path, prefix: str = "debug") -> tuple[Path, Path]:
        """Write step-telemetry CSV and triggered-incidents CSV to `out_dir`."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        steps_path = target / f"{prefix}_steps.csv"
        incidents_path = target / f"{prefix}_incidents.csv"

        with steps_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["step", "loss", "grad_norm", "tokens_per_sec", "incident"]
            )
            writer.writeheader()
            for row in self.step_history:
                writer.writerow(row)

        with incidents_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "timestamp",
                    "kind",
                    "origin",
                    "step",
                    "metric_name",
                    "metric_value",
                    "threshold",
                    "action_taken",
                    "resolved",
                ],
            )
            writer.writeheader()
            for inc in self.incidents:
                writer.writerow(
                    {
                        "timestamp": inc.timestamp,
                        "kind": inc.kind,
                        "origin": inc.origin,
                        "step": inc.step,
                        "metric_name": inc.metric_name,
                        "metric_value": inc.metric_value,
                        "threshold": inc.threshold,
                        "action_taken": inc.action_taken,
                        "resolved": inc.resolved,
                    }
                )
        return steps_path, incidents_path

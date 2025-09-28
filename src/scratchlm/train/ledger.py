"""GPU-hour and list-price ledger utilities (`cost/prices.yaml` and `cost/ledger.csv`)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml  # pyrefly: ignore[untyped-import]

MeasurementKind = Literal["measured", "modelled"]


@dataclass(frozen=True)
class LedgerEntry:
    """Single provenance row appended to cost/ledger.csv."""

    run_id: str
    timestamp: str
    stage: str
    arm: str
    seed: int
    hardware: str
    measurement_kind: MeasurementKind
    gpu_hours: float
    list_cost_inr: float
    cash_spent_inr: float
    tokens_processed: int
    notes: str = ""


def load_prices(prices_path: str | Path = Path("cost/prices.yaml")) -> dict[str, Any]:
    """Load dated public list-price table."""
    return yaml.safe_load(Path(prices_path).read_text(encoding="utf-8"))


def detect_hardware_key() -> str:
    """Identify active hardware profile matching keys in cost/prices.yaml."""
    import torch

    if not torch.cuda.is_available():
        return "cpu_ci"
    name = torch.cuda.get_device_name(0).lower()
    count = torch.cuda.device_count()
    if "3500" in name or "ada" in name:
        return "rtx_3500_ada_12gb"
    if "t4" in name:
        return "kaggle_2x_t4" if count >= 2 else "colab_t4"
    return "rtx_3500_ada_12gb"


def compute_list_cost_inr(
    hardware_key: str,
    gpu_hours: float,
    prices_path: str | Path = Path("cost/prices.yaml"),
) -> float:
    """Deterministically compute counterfactual INR list cost from cost/prices.yaml."""
    prices = load_prices(prices_path)
    hw_map = prices.get("hardware", {})
    if hardware_key not in hw_map:
        raise KeyError(f"Hardware key {hardware_key!r} missing from {prices_path}")
    rate = float(hw_map[hardware_key]["list_rate_inr_per_hour"])
    return round(rate * max(0.0, gpu_hours), 4)


def append_ledger_entry(
    *,
    run_id: str,
    stage: str,
    arm: str,
    seed: int,
    hardware_key: str,
    measurement_kind: MeasurementKind,
    gpu_hours: float,
    tokens_processed: int,
    notes: str = "",
    ledger_path: str | Path = Path("cost/ledger.csv"),
    prices_path: str | Path = Path("cost/prices.yaml"),
) -> LedgerEntry:
    """Append a deterministic compute provenance row to cost/ledger.csv (`cash_spent_inr=0.0`)."""
    list_cost = compute_list_cost_inr(hardware_key, gpu_hours, prices_path=prices_path)
    entry = LedgerEntry(
        run_id=run_id,
        timestamp=datetime.now(UTC).isoformat(),
        stage=stage,
        arm=arm,
        seed=seed,
        hardware=hardware_key,
        measurement_kind=measurement_kind,
        gpu_hours=round(gpu_hours, 6),
        list_cost_inr=list_cost,
        cash_spent_inr=0.0,
        tokens_processed=tokens_processed,
        notes=notes,
    )
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    fields = [
        "run_id",
        "timestamp",
        "stage",
        "arm",
        "seed",
        "hardware",
        "measurement_kind",
        "gpu_hours",
        "list_cost_inr",
        "cash_spent_inr",
        "tokens_processed",
        "notes",
    ]
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "run_id": entry.run_id,
                "timestamp": entry.timestamp,
                "stage": entry.stage,
                "arm": entry.arm,
                "seed": entry.seed,
                "hardware": entry.hardware,
                "measurement_kind": entry.measurement_kind,
                "gpu_hours": f"{entry.gpu_hours:.6f}",
                "list_cost_inr": f"{entry.list_cost_inr:.4f}",
                "cash_spent_inr": "0.0",
                "tokens_processed": entry.tokens_processed,
                "notes": entry.notes,
            }
        )
    return entry

"""Native PyTorch training loop, bits-per-byte evaluator, debug guards, and ablation runner."""

from scratchlm.train.eval_bpb import compute_bpb, evaluate_model_bpb
from scratchlm.train.guards import DebugIncident, TrainingGuards
from scratchlm.train.ledger import append_ledger_entry, compute_list_cost_inr, load_prices

__all__ = [
    "DebugIncident",
    "TrainingGuards",
    "append_ledger_entry",
    "compute_bpb",
    "compute_list_cost_inr",
    "evaluate_model_bpb",
    "load_prices",
]

"""Raw PyTorch Qwen3-0.6B post-training: SFT, Dr. GRPO, and same-compute SFT control."""

from scratchlm.posttrain.dr_grpo import DrGRPOConfig, DrGRPOResult, run_dr_grpo
from scratchlm.posttrain.qwen3 import (
    SYSTEM_PROMPT,
    format_extraction_messages,
    format_extraction_prompt,
    load_qwen3_base,
)
from scratchlm.posttrain.sft import SFTConfig, SFTResult, run_sft
from scratchlm.posttrain.sft_control import run_sft_control

__all__ = [
    "SYSTEM_PROMPT",
    "DrGRPOConfig",
    "DrGRPOResult",
    "SFTConfig",
    "SFTResult",
    "format_extraction_messages",
    "format_extraction_prompt",
    "load_qwen3_base",
    "run_dr_grpo",
    "run_sft",
    "run_sft_control",
]

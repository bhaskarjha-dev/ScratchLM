"""Qwen3-0.6B safetensors loader and deterministic thinking-off chat formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scratchlm.rl_env.schema import BenchmarkCase

SYSTEM_PROMPT = (
    "Extract Indian regulatory circular metadata, superseded circular IDs, and clause-level "
    "obligations as one valid JSON object matching the ExtractionOutput schema. "
    "Cite only exact spans and circular identifiers present in the input text."
)

MAX_ALLOWED_PARAMS = 999_999_999


def format_extraction_messages(case: BenchmarkCase) -> list[dict[str, str]]:
    """Build deterministic system+user chat messages for regulatory extraction."""
    user_body = (
        f"Circular Header & Context:\n{case.circular_text}\n\n"
        f"Target Clause:\n{case.clause_text}\n\n"
        "Return only a single JSON object."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]


def format_extraction_prompt(
    case: BenchmarkCase,
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
) -> str:
    """Apply Qwen3 chat template with thinking mode strictly disabled (`enable_thinking=False`)."""
    messages = format_extraction_messages(case)
    if getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            return str(rendered)
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return str(rendered)
    return f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{messages[1]['content']}<|im_end|>\n<|im_start|>assistant\n"


def count_model_parameters(model: torch.nn.Module) -> int:
    """Count unique model parameters cleanly without double-counting tied embeddings."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return total


def load_qwen3_base(
    model_path_or_id: str | Path = "Qwen/Qwen3-0.6B",
    *,
    revision: str | None = "c1899de289a04d12100db370d81485cdf75e47ca",
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    max_params: int = MAX_ALLOWED_PARAMS,
) -> tuple[Any, Any, int]:
    """Load Qwen3-0.6B (`safetensors` strictly) and verify sub-1B parameter count."""
    target = str(model_path_or_id)
    is_local = Path(target).exists()
    kwargs: dict[str, Any] = {"use_safetensors": True}
    if not is_local and revision:
        kwargs["revision"] = revision
    if dtype is not None:
        kwargs["dtype"] = dtype

    tokenizer: Any = AutoTokenizer.from_pretrained(
        target, **({"revision": revision} if (not is_local and revision) else {})
    )
    if tokenizer is None:
        raise RuntimeError(f"Failed to load tokenizer for {target}")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(target, **kwargs)
    param_count = count_model_parameters(model)
    if param_count > max_params:
        raise ValueError(
            f"Model parameter count {param_count:,} exceeds sub-1B ceiling {max_params:,}"
        )
    if device is not None:
        model = model.to(device)
    return model, tokenizer, param_count

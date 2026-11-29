"""Automated repository hygiene, size, privacy, ordering, and contract checks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import jsonschema  # pyrefly: ignore[untyped-import]

from scratchlm.rl_env import ExtractionEnv
from scratchlm.rl_env.datasets import load_rl_split
from scratchlm.train.ablation import verify_predictions_committed_before

MAX_TRACKED_BYTES = 200 * 1024
ALLOWED_LOCKFILES = {"uv.lock"}
FORBIDDEN_TERMS = (
    "litellm",
    "modal.com",
    "langfuse",
    "kramak",
    "my-career",
    "bhaskar.si",
)


def run_repo_hygiene_checks(root: Path, *, require_local_exclude: bool = True) -> list[str]:
    """Verify git exclusions, <= 200 KB file size cap, zero tiktoken/trl runtime deps, and clean text."""
    errors: list[str] = []
    gitignore = (
        (root / ".gitignore").read_text(encoding="utf-8") if (root / ".gitignore").exists() else ""
    )
    check_local_exclude = (
        require_local_exclude or (root / ".spec").exists() or (root / "CONTRACT.md").exists()
    )
    exclude = (
        (root / ".git" / "info" / "exclude").read_text(encoding="utf-8")
        if (root / ".git" / "info" / "exclude").exists()
        else ""
    )
    for token in (".spec/", "CONTRACT.md"):
        if token not in gitignore:
            errors.append(f".gitignore missing exclusion '{token}'")
        if check_local_exclude and token not in exclude:
            errors.append(f".git/info/exclude missing exclusion '{token}'")

    # Verify pyproject.toml never pulls tiktoken or trl directly.
    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8").lower()
    for banned_dep in ('"tiktoken', '"trl', '"vllm', '"litellm'):
        if banned_dep in pyproject_text:
            errors.append(f"Banned dependency prefix {banned_dep} in pyproject.toml")

    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    candidates = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    for rel in candidates:
        if rel.startswith(".spec") or rel == "CONTRACT.md":
            errors.append(f"Private planning path un-excluded in git: {rel}")
        if rel in ALLOWED_LOCKFILES:
            continue
        fp = root / rel
        if fp.is_file() and fp.stat().st_size > MAX_TRACKED_BYTES:
            errors.append(
                f"Tracked/unignored file exceeds 200 KB cap ({fp.stat().st_size} B): {rel}"
            )

    scan_targets = [
        root / "src",
        root / "tests",
        root / "scripts",
        root / "docs",
        root / "README.md",
        root / "AGENTS.md",
    ]
    for target in scan_targets:
        if not target.exists():
            continue
        files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
        for p in files:
            if p.suffix in (".jsonl", ".png", ".pyc", ".bin", ".safetensors"):
                continue
            if p.name == "checks.py":
                continue
            content = p.read_text(encoding="utf-8", errors="ignore").lower()
            for term in FORBIDDEN_TERMS:
                if term in content:
                    errors.append(f"Forbidden reference '{term}' in {p.relative_to(root)}")
            if (
                p.is_relative_to(root / "src" / "scratchlm" / "tokenizer")
                and "import tiktoken" in content
            ):
                errors.append(f"Tokenizer module illegally imports tiktoken: {p.relative_to(root)}")
    return errors


def run_contract_and_integrity_checks(
    root: Path, *, require_ablation_commit: bool = True
) -> list[str]:
    """Validate C2/C8 schemas, ablation prediction order, and RL extraction env smoke check."""
    errors: list[str] = []
    c2_schema = json.loads(
        (root / "contracts" / "c2_results.schema.json").read_text(encoding="utf-8")
    )
    c8_schema = json.loads(
        (root / "contracts" / "c8_evidence.schema.json").read_text(encoding="utf-8")
    )

    for res_file in (root / "results").rglob("results.json") if (root / "results").exists() else []:
        payload = json.loads(res_file.read_text(encoding="utf-8"))
        # Only validate C2 RunResults envelopes that carry suite_kind.
        if "suite_kind" in payload:
            try:
                jsonschema.validate(instance=payload, schema=c2_schema)
            except jsonschema.ValidationError as exc:
                errors.append(f"C2 schema violation in {res_file.relative_to(root)}: {exc.message}")

    ev_path = root / "evidence.json"
    if ev_path.exists():
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=ev, schema=c8_schema)
        except jsonschema.ValidationError as exc:
            errors.append(f"C8 schema violation in evidence.json: {exc.message}")

    ablation_summary = (
        list((root / "results" / "ablations").glob("*/ablation_summary.json"))
        if (root / "results" / "ablations").exists()
        else []
    )
    if ablation_summary:
        ok, msg = verify_predictions_committed_before(
            root / "docs" / "ablations.md",
            repo_root=root,
            require_git_commit=require_ablation_commit,
        )
        if not ok:
            errors.append(f"Ablation prediction gate failed: {msg}")

    # Smoke-check RL env on standalone smoke split if present.
    smoke_path = root / "data" / "bakeoff_rl_smoke.jsonl"
    if smoke_path.exists():
        cases = load_rl_split("smoke", data_dir=root / "data")
        if cases:
            env = ExtractionEnv(cases)
            obs = env.reset(index=0)
            res = env.step(cases[0].target.model_dump_json())
            if res.reward <= 0.0 or obs["case_id"] != cases[0].case_id:
                errors.append("RL env smoke test failed on gold completion.")
    return errors


def run_all_checks(root: Path, *, ci_mode: bool = False) -> tuple[bool, list[str]]:
    """Run all repository hygiene, schema, and integrity gates."""
    errors: list[str] = []
    errors.extend(run_repo_hygiene_checks(root, require_local_exclude=not ci_mode))
    errors.extend(run_contract_and_integrity_checks(root, require_ablation_commit=not ci_mode))
    return len(errors) == 0, errors

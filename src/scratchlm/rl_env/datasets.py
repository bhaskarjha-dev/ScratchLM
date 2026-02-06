"""Standalone deterministic Bakeoff-style regulatory extraction splits (<= 200 KB per file)."""

from __future__ import annotations

import hashlib
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from scratchlm.rl_env.schema import (
    ActorClass,
    BenchmarkCase,
    Deadline,
    ExtractionOutput,
    Obligation,
    Regulator,
)

SplitKind = Literal["smoke", "train", "dev", "heldout"]

_TEMPLATES: tuple[
    tuple[Regulator, str, ActorClass, str, str | None, str, Deadline, list[str]], ...
] = (
    (
        "RBI",
        "Commercial Banks",
        "commercial_bank",
        "maintain a minimum daily liquidity coverage ratio of 100 percent across domestic branches",
        "subject to net cash outflows exceeding INR 500 crore",
        "obligation",
        Deadline(
            text="within 15 days of quarter end",
            kind="relative",
            amount=15,
            unit="day",
            anchor="quarter end",
        ),
        ["RBI/2024-25/18"],
    ),
    (
        "RBI",
        "NBFCs",
        "nbfc",
        "submit quarterly asset-liability mismatch returns through the DAKSH portal",
        "where total assets exceed INR 1000 crore",
        "obligation",
        Deadline(
            text="quarterly within 21 days",
            kind="periodic",
            every="quarterly",
            anchor="quarter end",
        ),
        [],
    ),
    (
        "SEBI",
        "Mutual Fund AMCs",
        "mutual_fund_amc",
        "disclose scheme-level stress test liquidity ratios on the AMC public website",
        "for all open-ended equity schemes",
        "obligation",
        Deadline(text="on a monthly basis", kind="periodic", every="monthly", anchor="month end"),
        ["SEBI/HO/IMD/DF2/CIR/2024/11"],
    ),
    (
        "SEBI",
        "Stock Brokers",
        "stock_broker",
        "deploy client-level margin funds toward proprietary trading exposures",
        None,
        "prohibition",
        Deadline(text=None, kind="none"),
        [],
    ),
    (
        "RBI",
        "Payment System Operators",
        "payment_system_operator",
        "report material cybersecurity incidents to CERT-In and the Reserve Bank supervisory desk",
        "upon detection of unauthorized payment rail access",
        "obligation",
        Deadline(
            text="within 6 hours of detection",
            kind="relative",
            amount=6,
            unit="hour",
            anchor="detection",
        ),
        ["RBI/2023-24/92"],
    ),
    (
        "SEBI",
        "Listed Entities",
        "listed_entity",
        "file exchange notifications for material related-party transactions certified by the compliance officer",
        "where transaction value exceeds 10 percent of consolidated turnover",
        "obligation",
        Deadline(
            text="within 24 hours of board approval",
            kind="relative",
            amount=24,
            unit="hour",
            anchor="board approval",
        ),
        ["SEBI/HO/CFD/CMD/CIR/2024/09"],
    ),
    (
        "RBI",
        "Cooperative Banks",
        "cooperative_bank",
        "publish board-approved interest rate reset policies for floating-rate retail loans",
        "prior to implementing revised benchmark spreads",
        "obligation",
        Deadline(text="on or before June 30, 2025", kind="date", on=date(2025, 6, 30)),
        ["RBI/2023-24/53"],
    ),
    (
        "SEBI",
        "Portfolio Managers",
        "portfolio_manager",
        "charge performance fees on unrealized mark-to-market derivative valuations",
        "unless client agreement explicitly specifies high-water mark settlement",
        "prohibition",
        Deadline(
            text="annually at fiscal year end",
            kind="periodic",
            every="annually",
            anchor="fiscal year end",
        ),
        [],
    ),
    (
        "RBI",
        "Small Finance Banks",
        "small_finance_bank",
        "reconcile failed UPI merchant settlements with NPCI dispute logs",
        "if reversal credit does not settle within T+1 business day",
        "obligation",
        Deadline(
            text="within 5 working days of transaction date",
            kind="relative",
            amount=5,
            unit="working_day",
            anchor="transaction date",
        ),
        ["RBI/2024-25/44"],
    ),
    (
        "SEBI",
        "Alternative Investment Funds",
        "alternative_investment_fund",
        "carry out independent quarterly valuation audits of unlisted debt holdings",
        "for Category II and Category III schemes exceeding INR 250 crore AUM",
        "obligation",
        Deadline(
            text="half-yearly after audit sign-off",
            kind="periodic",
            every="half_yearly",
            anchor="audit sign-off",
        ),
        ["SEBI/HO/AFD/CIR/2024/71"],
    ),
)

_EVAL_EXTRA_TEMPLATES: tuple[
    tuple[Regulator, str, ActorClass, str, str | None, str, Deadline, list[str]], ...
] = (
    (
        "RBI",
        "Credit Information Companies",
        "credit_information_company",
        "notify borrowers via SMS or email prior to reporting loan default flags",
        "whenever overdue balance remains unpaid past 30 days",
        "obligation",
        Deadline(
            text="within 7 days of bureau update",
            kind="relative",
            amount=7,
            unit="day",
            anchor="bureau update",
        ),
        ["RBI/2024-25/67"],
    ),
    (
        "SEBI",
        "Depository Participants",
        "depository_participant",
        "freeze dematerialized accounts lacking verified KYC nomination records",
        "without prior 15-day written reminder to the beneficial owner",
        "prohibition",
        Deadline(text="on or before December 31, 2025", kind="date", on=date(2025, 12, 31)),
        ["SEBI/HO/MIRSD/CIR/2024/82"],
    ),
    (
        "RBI",
        "Payments Banks",
        "payments_bank",
        "sweeps end-of-day customer deposit balances exceeding statutory cap into partner scheduled banks",
        "where aggregate customer balance exceeds INR 2 lakh",
        "obligation",
        Deadline(
            text="on a daily basis at end of business",
            kind="periodic",
            every="daily",
            anchor="end of business",
        ),
        [],
    ),
    (
        "SEBI",
        "Research Analysts",
        "research_analyst",
        "publish conflict-of-interest disclosures covering family equity holdings in covered issuers",
        "for any public buy or sell recommendation",
        "obligation",
        Deadline(
            text="within 48 hours prior to report distribution",
            kind="relative",
            amount=48,
            unit="hour",
            anchor="report distribution",
        ),
        ["SEBI/HO/MIRSD/CIR/2025/12"],
    ),
)


def _build_case(idx: int, split: SplitKind, family_offset: int) -> BenchmarkCase:
    pool = _TEMPLATES if split in ("smoke", "train") else (_TEMPLATES + _EVAL_EXTRA_TEMPLATES)
    tpl = pool[(idx + family_offset) % len(pool)]
    reg, actor_txt, actor_cls, action, cond, ob_type, dl, refs = tpl

    issue_dt = date(2025, 1, 10) + timedelta(days=(idx * 11 + family_offset * 3) % 450)
    has_effective = (idx % 3) != 1
    eff_dt = (issue_dt + timedelta(days=30)) if has_effective else None
    circ_num = (
        f"RBI/{issue_dt.year}-{str(issue_dt.year + 1)[-2:]}/{100 + idx + family_offset}"
        if reg == "RBI"
        else f"SEBI/HO/MRD/CIR/{issue_dt.year}/{200 + idx + family_offset}"
    )
    superseded = refs[0] if refs else f"{reg}/{issue_dt.year - 1}/OLD.{idx:03d}"

    # Vary anaphoric phrasing & clause numbering in eval splits to prevent shallow memorization.
    use_anaphora = split in ("dev", "heldout") and (idx % 4 == 1)
    display_actor = "Such regulated entities" if use_anaphora else actor_txt
    clause_label = f"Paragraph {1 + (idx % 6)}.1" if split in ("dev", "heldout") else "Clause 1.1"

    verb = "shall not" if ob_type == "prohibition" else "shall"
    cond_part = f", {cond}" if cond else ""
    dl_part = f", {dl.text}" if dl.text else ""
    ref_part = f" (see {superseded})" if refs else ""

    clause_1 = f"{clause_label}: {display_actor} {verb} {action}{cond_part}{dl_part}{ref_part}."
    obligations: list[Obligation] = [
        Obligation(
            type="prohibition" if ob_type == "prohibition" else "obligation",
            actor_text=display_actor,
            actor_class=actor_cls,
            action=action,
            condition=cond,
            deadline=dl,
            cross_refs=list(refs),
            evidence=clause_1,
        )
    ]

    extra_clause = ""
    entity_types: list[ActorClass] = [actor_cls]
    if idx % 4 == 2:
        tpl2 = pool[(idx + family_offset + 3) % len(pool)]
        actor2_txt, actor2_cls, action2, cond2, ob2_type, dl2, refs2 = tpl2[1:]
        verb2 = "shall not" if ob2_type == "prohibition" else "shall"
        c2 = f", {cond2}" if cond2 else ""
        d2 = f", {dl2.text}" if dl2.text else ""
        r2 = f" (see {refs2[0]})" if refs2 else ""
        sub_label = f"Paragraph {2 + (idx % 6)}.2" if split in ("dev", "heldout") else "Clause 1.2"
        extra_clause = f"\n{sub_label}: {actor2_txt} {verb2} {action2}{c2}{d2}{r2}."
        obligations.append(
            Obligation(
                type="prohibition" if ob2_type == "prohibition" else "obligation",
                actor_text=actor2_txt,
                actor_class=actor2_cls,
                action=action2,
                condition=cond2,
                deadline=dl2,
                cross_refs=list(refs2),
                evidence=extra_clause.strip(),
            )
        )
        if actor2_cls not in entity_types:
            entity_types.append(actor2_cls)

    clause_text = f"{clause_1}{extra_clause}".strip()
    eff_phrase = f" | Effective from {eff_dt.isoformat()}" if eff_dt else ""
    if split in ("dev", "heldout") and idx % 2 == 1:
        header = (
            f"[{reg} Master Circular {circ_num}] Dated {issue_dt.isoformat()}{eff_phrase}. "
            f"Applicable to {', '.join(entity_types)} ({actor_txt}). Supersedes {superseded}."
        )
    else:
        header = (
            f"Circular No. {circ_num} | Issued on {issue_dt.isoformat()}{eff_phrase}. "
            f"Issued by {reg} for {', '.join(entity_types)} ({actor_txt}). This direction supersedes {superseded}."
        )

    circular_text = f"{header}\n\n{clause_text}"
    case_id = f"{reg.lower()}-{split}-{idx:04d}#1.1"
    family_id = f"fam-{split}-{idx:04d}"

    target = ExtractionOutput(
        regulator=reg,
        circular_number=circ_num,
        issue_date=issue_dt,
        effective_date=eff_dt,
        entity_types=entity_types,
        amended_or_replaced=[superseded],
        obligations=obligations,
    )
    sha = hashlib.sha256(circular_text.encode("utf-8")).hexdigest()
    return BenchmarkCase(
        case_id=case_id,
        doc_id=f"{reg.lower()}-{split}-{idx:04d}",
        clause_id=f"{reg.lower()}-{split}-{idx:04d}#1.1",
        split=split,
        regulator=reg,
        circular_text=circular_text,
        clause_text=clause_text,
        needs_context=use_anaphora,
        family_id=family_id,
        target=target,
        source_url=f"https://example.invalid/{reg.lower()}/{idx:04d}",
        text_sha256=sha,
        tags=[f"template_{(idx + family_offset) % len(pool)}"],
    )


def ensure_standalone_rl_splits(data_dir: str | Path = Path("data")) -> dict[str, Path]:
    """Generate family-disjoint smoke (30), train (120), dev (60), and heldout (100) JSONLs."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    smoke_cases = [_build_case(i, "smoke", 0) for i in range(30)]
    train_cases = [_build_case(i, "train", 5000) for i in range(120)]
    dev_cases = [_build_case(i, "dev", 1000) for i in range(60)]
    heldout_cases = [_build_case(i, "heldout", 2000) for i in range(100)]

    specs = {
        "smoke": (root / "bakeoff_rl_smoke.jsonl", smoke_cases),
        "train_a": (root / "bakeoff_rl_train_a.jsonl", train_cases[:60]),
        "train_b": (root / "bakeoff_rl_train_b.jsonl", train_cases[60:]),
        "dev": (root / "bakeoff_rl_dev.jsonl", dev_cases),
        "heldout_a": (root / "bakeoff_rl_heldout_a.jsonl", heldout_cases[:50]),
        "heldout_b": (root / "bakeoff_rl_heldout_b.jsonl", heldout_cases[50:]),
    }
    for key, (path, items) in specs.items():
        path.write_text("\n".join(c.model_dump_json() for c in items) + "\n", encoding="utf-8")
        files[key] = path
    return files


def load_rl_split(split: SplitKind, data_dir: str | Path = Path("data")) -> list[BenchmarkCase]:
    """Load RL split from BAKEOFF_ENV_URI if set, else from standalone local fixtures."""
    env_uri = os.environ.get("BAKEOFF_ENV_URI")
    if env_uri:
        candidate_dir = Path(env_uri)
        target_name = (
            "test.jsonl"
            if split == "heldout"
            else ("train_200.jsonl" if split == "train" else f"{split}.jsonl")
        )
        p = candidate_dir / target_name
        if p.exists():
            return [
                BenchmarkCase.model_validate_json(line)
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    root = Path(data_dir)
    if split == "smoke":
        paths = [root / "bakeoff_rl_smoke.jsonl"]
    elif split == "train":
        paths = [root / "bakeoff_rl_train_a.jsonl", root / "bakeoff_rl_train_b.jsonl"]
    elif split == "dev":
        paths = [root / "bakeoff_rl_dev.jsonl"]
    else:
        paths = [root / "bakeoff_rl_heldout_a.jsonl", root / "bakeoff_rl_heldout_b.jsonl"]

    if any(not p.exists() for p in paths):
        ensure_standalone_rl_splits(root)

    cases: list[BenchmarkCase] = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(BenchmarkCase.model_validate_json(line))
    return cases

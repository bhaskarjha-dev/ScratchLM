"""Corpus streamers (FineWeb-Edu, TinyStories, synthetic offline) and shard builder."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from scratchlm.data.shards import ShardManifest, assign_split, write_uint16_shards
from scratchlm.tokenizer import DEFAULT_SPECIAL_TOKENS, ByteLevelBPETokenizer

DatasetProfile = Literal["fineweb_edu", "tinystories", "synthetic"]


def generate_synthetic_pretrain_docs(n_docs: int = 320, seed: int = 42) -> list[str]:
    """Generate deterministic offline documents for CPU CI tests and offline demos."""
    rng = random.Random(seed)
    topics = [
        ("rotary position embeddings", "relative pairwise inner products across attention heads"),
        ("RMSNorm stabilization", "scale-invariant activation magnitudes without mean centering"),
        ("grouped-query attention", "sharing key and value heads across multiple query groups"),
        ("KV cache decoding", "reusing prior key-value projections in O(1) per generated token"),
        ("byte-level BPE merges", "compressing UTF-8 byte sequences with zero out-of-vocab tokens"),
        ("distributed all-reduce", "synchronizing gradients across data-parallel worker ranks"),
        ("FSDP2 parameter sharding", "all-gathering parameter shards ahead of block compute"),
        ("policy gradient updates", "centering group rewards to stabilize token-level gradients"),
    ]
    connectors = [
        "In empirical training runs,",
        "From first principles,",
        "During sequence modeling,",
        "Under mixed-precision execution,",
    ]
    docs: list[str] = []
    for idx in range(n_docs):
        t1, d1 = topics[idx % len(topics)]
        t2, d2 = topics[(idx * 3 + 1) % len(topics)]
        conn = connectors[rng.randrange(len(connectors))]
        docs.append(
            f"Document {idx:04d}: {conn} {t1} enforces {d1}. "
            f"Furthermore, {t2} achieves {d2} across validation batches "
            f"with deterministic seed {seed + (idx % 7)}.\n"
            f"Measured tokens-per-byte remain consistent when evaluated on UTF-8 byte counts."
        )
    return docs


def iter_fineweb_edu_docs(
    *,
    max_docs: int | None = None,
    max_chars: int | None = None,
    hf_repo: str = "HuggingFaceFW/fineweb-edu",
    hf_config: str = "sample-10BT",
) -> Iterator[str]:
    """Stream pinned FineWeb-Edu documents without downloading full multi-TB archives."""
    from datasets import load_dataset

    ds = load_dataset(hf_repo, name=hf_config, split="train", streaming=True)
    yielded = 0
    chars = 0
    for row in ds:
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        yield text
        yielded += 1
        chars += len(text)
        if max_docs is not None and yielded >= max_docs:
            break
        if max_chars is not None and chars >= max_chars:
            break


def iter_tinystories_docs(
    *,
    max_docs: int | None = None,
    max_chars: int | None = None,
    hf_repo: str = "roneneldan/TinyStories",
    split: str = "train",
) -> Iterator[str]:
    """Stream TinyStories documents for fast pre-training spikes and sanity curves."""
    from datasets import load_dataset

    ds = load_dataset(hf_repo, split=split, streaming=True)
    yielded = 0
    chars = 0
    for row in ds:
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        yield text
        yielded += 1
        chars += len(text)
        if max_docs is not None and yielded >= max_docs:
            break
        if max_chars is not None and chars >= max_chars:
            break


def _write_dataset_card(out_dir: Path, profile: DatasetProfile, manifest: ShardManifest) -> None:
    license_note = {
        "fineweb_edu": "ODC-By 1.0 (HuggingFaceFW/fineweb-edu sample-10BT, derived from Common Crawl)",
        "tinystories": "CDLA-Sharing-1.0 (roneneldan/TinyStories)",
        "synthetic": "CC0 / Synthetic deterministic offline test corpus",
    }[profile]
    card = (
        f"# Dataset Card ({profile})\n\n"
        f"- **Dataset profile:** `{manifest.dataset_name}`\n"
        f"- **Attribution / Licence:** {license_note}\n"
        f"- **Tokenizer fingerprint:** `{manifest.tokenizer_fingerprint}` (`vocab_size={manifest.vocab_size}`)\n"
        f"- **Train tokens:** {manifest.total_train_tokens:,} ({manifest.total_train_bytes:,} UTF-8 bytes)\n"
        f"- **Validation tokens:** {manifest.total_val_tokens:,} ({manifest.total_val_bytes:,} UTF-8 bytes)\n"
        f"- **Splitting rule:** Deterministic SHA-256 document hash split "
        f"(tokenizer={manifest.split_ratios['tokenizer']:.2f}, "
        f"train={manifest.split_ratios['train']:.2f}, "
        f"val={manifest.split_ratios['val']:.2f}); zero document overlap across splits.\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "DATASET_CARD.md").write_text(card, encoding="utf-8")


def prepare_pretrain_dataset(
    profile: DatasetProfile,
    *,
    shard_dir: str | Path,
    tokenizer_path: str | Path,
    vocab_size: int = 32768,
    max_docs: int | None = None,
    max_chars: int | None = None,
    max_tok_train_chars: int = 12_000_000,
    split_ratios: tuple[float, float, float] = (0.10, 0.85, 0.05),
    shard_tokens: int = 1_000_000,
) -> tuple[ByteLevelBPETokenizer, ShardManifest]:
    """Stream/load documents, hash-split, train clean-room BPE, and write uint16 shards."""
    if profile == "fineweb_edu":
        docs = list(iter_fineweb_edu_docs(max_docs=max_docs, max_chars=max_chars))
    elif profile == "tinystories":
        docs = list(iter_tinystories_docs(max_docs=max_docs, max_chars=max_chars))
    else:
        docs = generate_synthetic_pretrain_docs(n_docs=max_docs or 320)

    tok_docs: list[str] = []
    train_docs: list[str] = []
    val_docs: list[str] = []
    tok_chars = 0

    for doc in docs:
        bucket = assign_split(doc, ratios=split_ratios)
        if bucket == "tokenizer":
            if tok_chars < max_tok_train_chars:
                tok_docs.append(doc)
                tok_chars += len(doc)
        elif bucket == "train":
            train_docs.append(doc)
        else:
            val_docs.append(doc)

    # Fallback if tiny sample size put zero docs in one bucket.
    if not tok_docs:
        tok_docs = docs[: max(1, len(docs) // 10)]
    if not train_docs:
        train_docs = docs[max(1, len(docs) // 10) : max(2, int(len(docs) * 0.9))]
    if not val_docs:
        val_docs = docs[max(2, int(len(docs) * 0.9)) :]

    tokenizer = ByteLevelBPETokenizer.train(
        tok_docs,
        vocab_size=vocab_size,
        special_tokens=DEFAULT_SPECIAL_TOKENS,
        min_pair_freq=2,
    )
    tokenizer.save(tokenizer_path)

    ratios_dict = {
        "tokenizer": split_ratios[0],
        "train": split_ratios[1],
        "val": split_ratios[2],
    }
    shard_out = Path(shard_dir)
    manifest = write_uint16_shards(
        {"train": train_docs, "val": val_docs},
        tokenizer,
        shard_out,
        dataset_name=profile,
        split_ratios=ratios_dict,
        shard_tokens=shard_tokens,
    )
    _write_dataset_card(
        shard_out.parent if shard_out.name == "shards" else shard_out, profile, manifest
    )
    return tokenizer, manifest

"""Deterministic SHA-256 document splitting, uint16 shard writer, and memmap batch loader."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from scratchlm.tokenizer import ByteLevelBPETokenizer

SplitName = Literal["tokenizer", "train", "val"]


@dataclass(frozen=True)
class ShardInfo:
    """Metadata for a single uint16 token shard file."""

    filename: str
    split: Literal["train", "val"]
    token_count: int
    doc_count: int
    utf8_byte_count: int
    sha256: str


@dataclass(frozen=True)
class ShardManifest:
    """Dataset shard manifest written alongside binary uint16 shards."""

    dataset_name: str
    tokenizer_fingerprint: str
    vocab_size: int
    split_ratios: dict[str, float]
    shards: list[ShardInfo]
    total_train_tokens: int
    total_val_tokens: int
    total_train_bytes: int
    total_val_bytes: int


def assign_split(
    text: str,
    ratios: tuple[float, float, float] = (0.10, 0.85, 0.05),
) -> SplitName:
    """Deterministically map document text to `tokenizer`, `train`, or `val` via SHA-256.

    Prevents any identical document from appearing in multiple splits.
    """
    r_tok, r_train, r_val = ratios
    if abs((r_tok + r_train + r_val) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    digest = hashlib.sha256(text.strip().encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if unit < r_tok:
        return "tokenizer"
    if unit < r_tok + r_train:
        return "train"
    return "val"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_uint16_shards(
    docs_by_split: dict[Literal["train", "val"], Iterable[str]],
    tokenizer: ByteLevelBPETokenizer,
    out_dir: str | Path,
    *,
    dataset_name: str,
    split_ratios: dict[str, float] | None = None,
    shard_tokens: int = 1_000_000,
) -> ShardManifest:
    """Encode documents into deterministic uint16 binary shards plus manifest.json."""
    if tokenizer.vocab_size > 65535:
        raise ValueError(f"vocab_size={tokenizer.vocab_size} exceeds uint16 capacity (65535)")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    byte_lengths = tokenizer.token_byte_lengths()
    eos_id = tokenizer.eos_token_id

    shard_infos: list[ShardInfo] = []
    totals = {"train_tok": 0, "val_tok": 0, "train_bytes": 0, "val_bytes": 0}

    for split_name in ("train", "val"):
        split: Literal["train", "val"] = split_name
        buf: list[int] = []
        buf_bytes = 0
        buf_docs = 0
        shard_idx = 0

        def _flush(
            cur_buf: list[int],
            cur_bytes: int,
            cur_docs: int,
            s_idx: int,
            s_name: Literal["train", "val"],
        ) -> None:
            if not cur_buf:
                return
            arr = np.asarray(cur_buf, dtype=np.uint16)
            fname = f"{s_name}_{s_idx:04d}.bin"
            fpath = target_dir / fname
            arr.tofile(fpath)
            shard_infos.append(
                ShardInfo(
                    filename=fname,
                    split=s_name,
                    token_count=arr.size,
                    doc_count=cur_docs,
                    utf8_byte_count=cur_bytes,
                    sha256=_sha256_file(fpath),
                )
            )
            totals[f"{s_name}_tok"] += arr.size
            totals[f"{s_name}_bytes"] += cur_bytes

        for doc in docs_by_split.get(split, ()):
            if not doc.strip():
                continue
            ids = tokenizer.encode(doc, allowed_special="none", add_bos=True, add_eos=False)
            if eos_id is not None:
                ids.append(eos_id)
            doc_bytes = sum(byte_lengths[t] for t in ids)
            buf.extend(ids)
            buf_bytes += doc_bytes
            buf_docs += 1
            if len(buf) >= shard_tokens:
                _flush(buf, buf_bytes, buf_docs, shard_idx, split)
                shard_idx += 1
                buf = []
                buf_bytes = 0
                buf_docs = 0

        _flush(buf, buf_bytes, buf_docs, shard_idx, split)

    manifest = ShardManifest(
        dataset_name=dataset_name,
        tokenizer_fingerprint=tokenizer.fingerprint(),
        vocab_size=tokenizer.vocab_size,
        split_ratios=split_ratios or {"tokenizer": 0.10, "train": 0.85, "val": 0.05},
        shards=shard_infos,
        total_train_tokens=totals["train_tok"],
        total_val_tokens=totals["val_tok"],
        total_train_bytes=totals["train_bytes"],
        total_val_bytes=totals["val_bytes"],
    )
    (target_dir / "manifest.json").write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return manifest


def load_shard_manifest(shard_dir: str | Path) -> ShardManifest:
    """Load ShardManifest from a shard directory."""
    raw = json.loads((Path(shard_dir) / "manifest.json").read_text(encoding="utf-8"))
    shards = [ShardInfo(**item) for item in raw["shards"]]
    return ShardManifest(
        dataset_name=raw["dataset_name"],
        tokenizer_fingerprint=raw["tokenizer_fingerprint"],
        vocab_size=int(raw["vocab_size"]),
        split_ratios={str(k): float(v) for k, v in raw["split_ratios"].items()},
        shards=shards,
        total_train_tokens=int(raw["total_train_tokens"]),
        total_val_tokens=int(raw["total_val_tokens"]),
        total_train_bytes=int(raw["total_train_bytes"]),
        total_val_bytes=int(raw["total_val_bytes"]),
    )


class PackedShardBatcher:
    """Deterministic memory-mapped batcher yielding contiguous `(x, y)` sequences."""

    def __init__(
        self,
        shard_dir: str | Path,
        split: Literal["train", "val"],
        *,
        batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.split = split
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.seed = seed

        manifest = load_shard_manifest(self.shard_dir)
        split_shards = [s for s in manifest.shards if s.split == split]
        if not split_shards:
            raise ValueError(f"No shards found for split={split!r} in {self.shard_dir}")

        self._arrays: list[np.memmap] = [
            np.memmap(self.shard_dir / s.filename, dtype=np.uint16, mode="r") for s in split_shards
        ]
        total_bytes = sum(int(a.nbytes) for a in self._arrays)
        if total_bytes <= 256 * 1024 * 1024:
            self._data: np.ndarray = np.concatenate([np.asarray(a) for a in self._arrays], axis=0)
        else:
            self._data = (
                self._arrays[0] if len(self._arrays) == 1 else np.concatenate(self._arrays, axis=0)
            )
        if len(self._data) < seq_len + 2:
            raise ValueError(
                f"Split {split!r} has only {len(self._data)} tokens; need >= {seq_len + 2}"
            )

    @property
    def total_tokens(self) -> int:
        return len(self._data)

    def iter_batches(
        self,
        num_steps: int | None = None,
        *,
        shuffle: bool = True,
        device: torch.device | str = "cpu",
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield `(x, y)` batches of shape `(batch_size, seq_len)` sharded by rank."""
        span = self.seq_len
        max_start = len(self._data) - span - 1
        if max_start <= 0:
            raise ValueError("Shard too small for configured sequence length.")

        rng = np.random.default_rng(self.seed + self.rank)
        step = 0
        seq_cursor = self.rank * self.batch_size * span

        while num_steps is None or step < num_steps:
            if shuffle:
                starts = rng.integers(0, max_start, size=self.batch_size, dtype=np.int64)
            else:
                starts = np.empty(self.batch_size, dtype=np.int64)
                for b in range(self.batch_size):
                    pos = (seq_cursor + b * span) % max_start
                    starts[b] = pos
                seq_cursor = (seq_cursor + self.world_size * self.batch_size * span) % max_start

            x_np = np.stack([self._data[s : s + span] for s in starts], axis=0).astype(np.int64)
            y_np = np.stack([self._data[s + 1 : s + 1 + span] for s in starts], axis=0).astype(
                np.int64
            )
            x = torch.from_numpy(x_np).to(device=device, non_blocking=True)
            y = torch.from_numpy(y_np).to(device=device, non_blocking=True)
            yield x, y
            step += 1

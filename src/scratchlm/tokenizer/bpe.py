"""Clean-room byte-level BPE trainer and encoder with an indexed priority queue.

Zero external tokenizer runtime dependency (`tiktoken` is never imported or wrapped).
Base vocabulary entries 0..255 represent raw UTF-8 byte values in order, followed by
deterministic learned BPE merges and explicit special tokens.
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import regex  # pyrefly: ignore[untyped-import]

CL100K_PRETOKEN_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"
    r"|[^\r\n\p{L}\p{N}]?+\p{L}++"
    r"|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+"
    r"|\s++$"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<|bos|>", "<|eos|>", "<|pad|>")

AllowedSpecial = Literal["all", "none"] | set[str] | frozenset[str]


def _pair_counts_for_word(word: Sequence[int]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for i in range(len(word) - 1):
        counts[(word[i], word[i + 1])] += 1
    return counts


def _merge_word(word: Sequence[int], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Merge all non-overlapping occurrences of `pair` left-to-right into `new_id`."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class ByteLevelBPETokenizer:
    """Deterministic clean-room byte-level BPE tokenizer.

    Attributes:
        pattern: Pre-tokenization regex pattern compiled via the `regex` package.
        merges: Ordered mapping of `(left_id, right_id) -> merged_id`.
        merge_ranks: Ordered mapping of `(left_id, right_id) -> rank` (0-indexed).
        special_tokens: Mapping of special token string -> integer token ID.
        vocab: Mapping of token ID -> raw token bytes.
    """

    def __init__(
        self,
        *,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: dict[str, int] | None = None,
        pattern: str = CL100K_PRETOKEN_PATTERN,
        max_cache_size: int = 65536,
    ) -> None:
        self.pattern_str = pattern
        self._compiled_pattern = regex.compile(pattern)
        self.merges: dict[tuple[int, int], int] = dict(merges or {})
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (left, right), merged_id in self.merges.items():
            if left not in self.vocab or right not in self.vocab:
                raise ValueError(f"Invalid merge referencing missing token id: {(left, right)}")
            self.vocab[merged_id] = self.vocab[left] + self.vocab[right]

        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        if special_tokens is not None:
            for tok, tok_id in special_tokens.items():
                self.special_tokens[tok] = tok_id
                self.inverse_special_tokens[tok_id] = tok
        else:
            next_id = 256 + len(self.merges)
            for idx, tok in enumerate(DEFAULT_SPECIAL_TOKENS):
                tok_id = next_id + idx
                self.special_tokens[tok] = tok_id
                self.inverse_special_tokens[tok_id] = tok

        self._special_regex = self._compile_special_regex(self.special_tokens)
        self._max_cache_size = max_cache_size
        self._chunk_cache: dict[bytes, tuple[int, ...]] = {}

    @staticmethod
    def _compile_special_regex(special_tokens: dict[str, int]) -> regex.Pattern[str] | None:
        if not special_tokens:
            return None
        escaped = "|".join(regex.escape(k) for k in sorted(special_tokens, key=len, reverse=True))
        return regex.compile(f"({escaped})")

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including 256 byte tokens, merges, and special tokens."""
        return len(self.vocab) + len(self.special_tokens)

    @property
    def bos_token_id(self) -> int | None:
        """Return the BOS special token ID if registered."""
        return self.special_tokens.get("<|bos|>")

    @property
    def eos_token_id(self) -> int | None:
        """Return the EOS special token ID if registered."""
        return self.special_tokens.get("<|eos|>")

    @property
    def pad_token_id(self) -> int | None:
        """Return the PAD special token ID if registered."""
        return self.special_tokens.get("<|pad|>")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        *,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        pattern: str = CL100K_PRETOKEN_PATTERN,
        min_pair_freq: int = 2,
    ) -> ByteLevelBPETokenizer:
        """Train byte-level BPE merges from an iterable of UTF-8 documents.

        Uses pre-token multiplicity deduplication plus an indexed max-heap so each
        merge touches only unique pre-tokens containing the winning byte pair.
        """
        num_special = len(special_tokens)
        min_required = 256 + num_special
        if vocab_size < min_required:
            raise ValueError(
                f"vocab_size={vocab_size} must be >= {min_required} "
                f"(256 base bytes + {num_special} special tokens)"
            )

        num_merges = vocab_size - min_required
        compiled = regex.compile(pattern)

        # Deduplicate pre-tokens to avoid redundant scans across repeated words.
        chunk_freqs: Counter[bytes] = Counter()
        for doc in texts:
            if not doc:
                continue
            for piece in compiled.findall(doc):
                chunk_freqs[piece.encode("utf-8")] += 1

        words: list[tuple[int, ...]] = []
        word_freqs: list[int] = []
        for raw_bytes, freq in chunk_freqs.items():
            if len(raw_bytes) >= 2:
                words.append(tuple(raw_bytes))
                word_freqs.append(freq)

        pair_counts: dict[tuple[int, int], int] = {}
        pair_to_words: dict[tuple[int, int], set[int]] = {}
        for word_idx, (word, freq) in enumerate(zip(words, word_freqs, strict=True)):
            local_pairs = _pair_counts_for_word(word)
            for pair, cnt in local_pairs.items():
                pair_counts[pair] = pair_counts.get(pair, 0) + cnt * freq
                pair_to_words.setdefault(pair, set()).add(word_idx)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_pair_freq
        ]
        heapq.heapify(heap)

        merges: dict[tuple[int, int], int] = {}
        next_id = 256
        for _ in range(num_merges):
            best_pair: tuple[int, int] | None = None
            while heap:
                neg_cnt, candidate = heapq.heappop(heap)
                live_cnt = pair_counts.get(candidate, 0)
                if live_cnt >= min_pair_freq and -neg_cnt == live_cnt:
                    best_pair = candidate
                    break
            if best_pair is None:
                break

            merged_id = next_id
            next_id += 1
            merges[best_pair] = merged_id

            affected_indices = list(pair_to_words.pop(best_pair, set()))
            pair_counts.pop(best_pair, None)
            touched_pairs: set[tuple[int, int]] = set()

            for word_idx in affected_indices:
                old_word = words[word_idx]
                freq = word_freqs[word_idx]
                new_word = _merge_word(old_word, best_pair, merged_id)
                if new_word == old_word:
                    continue

                old_local = _pair_counts_for_word(old_word)
                new_local = _pair_counts_for_word(new_word)
                words[word_idx] = new_word

                for p, c in old_local.items():
                    if p == best_pair:
                        continue
                    remaining = pair_counts.get(p, 0) - c * freq
                    if remaining <= 0:
                        pair_counts.pop(p, None)
                    else:
                        pair_counts[p] = remaining
                        touched_pairs.add(p)
                    if p not in new_local:
                        holders = pair_to_words.get(p)
                        if holders is not None:
                            holders.discard(word_idx)
                            if not holders:
                                pair_to_words.pop(p, None)

                for p, c in new_local.items():
                    pair_counts[p] = pair_counts.get(p, 0) + c * freq
                    pair_to_words.setdefault(p, set()).add(word_idx)
                    touched_pairs.add(p)

            for p in touched_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= min_pair_freq:
                    heapq.heappush(heap, (-cnt, p))

        special_map = {tok: next_id + idx for idx, tok in enumerate(special_tokens)}
        return cls(merges=merges, special_tokens=special_map, pattern=pattern)

    def _encode_chunk_bytes(self, chunk: bytes) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        if not chunk:
            return ()
        if len(chunk) == 1:
            res = (chunk[0],)
            return res

        ids: list[int] = list(chunk)
        ranks = self.merge_ranks
        merges = self.merges

        while len(ids) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged_id = merges[best_pair]
            a, b = best_pair
            new_ids: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(merged_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        res = tuple(ids)
        if len(self._chunk_cache) < self._max_cache_size:
            self._chunk_cache[chunk] = res
        return res

    def _encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in self._compiled_pattern.findall(text):
            ids.extend(self._encode_chunk_bytes(piece.encode("utf-8")))
        return ids

    def encode(
        self,
        text: str,
        *,
        allowed_special: AllowedSpecial = "none",
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode UTF-8 text into integer token IDs.

        Args:
            text: Input string.
            allowed_special: `"all"` allows all registered special tokens, `"none"` encodes
                special strings as ordinary UTF-8 bytes, or provide an explicit allowlist set.
            add_bos: Prepend `<|bos|>` token ID when registered.
            add_eos: Append `<|eos|>` token ID when registered.
        """
        ids: list[int] = []
        if add_bos and self.bos_token_id is not None:
            ids.append(self.bos_token_id)

        if allowed_special == "none" or self._special_regex is None:
            ids.extend(self._encode_ordinary(text))
        else:
            allowed = set(self.special_tokens) if allowed_special == "all" else set(allowed_special)
            parts = self._special_regex.split(text)
            for part in parts:
                if not part:
                    continue
                if part in allowed and part in self.special_tokens:
                    ids.append(self.special_tokens[part])
                else:
                    ids.extend(self._encode_ordinary(part))

        if add_eos and self.eos_token_id is not None:
            ids.append(self.eos_token_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        allowed_special: AllowedSpecial = "none",
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[list[int]]:
        """Encode a sequence of strings sharing pre-token caches."""
        return [
            self.encode(
                text,
                allowed_special=allowed_special,
                add_bos=add_bos,
                add_eos=add_eos,
            )
            for text in texts
        ]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into a UTF-8 string."""
        byte_parts: list[bytes] = []
        for tok_id in ids:
            special = self.inverse_special_tokens.get(tok_id)
            if special is not None:
                if not skip_special_tokens:
                    byte_parts.append(special.encode("utf-8"))
                continue
            tok_bytes = self.vocab.get(tok_id)
            if tok_bytes is None:
                raise KeyError(f"Unknown token ID: {tok_id}")
            byte_parts.append(tok_bytes)
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def token_byte_lengths(self) -> list[int]:
        """Return UTF-8 byte length per token ID (`0` for special tokens) for exact BPB."""
        lengths = [0] * self.vocab_size
        for tok_id, raw in self.vocab.items():
            if 0 <= tok_id < len(lengths):
                lengths[tok_id] = len(raw)
        return lengths

    def fingerprint(self) -> str:
        """Return deterministic SHA-256 hex digest of merges, pattern, and special tokens."""
        payload = {
            "pattern": self.pattern_str,
            "merges": [[left, right, merged] for (left, right), merged in self.merges.items()],
            "special_tokens": sorted(self.special_tokens.items(), key=lambda item: item[1]),
        }
        canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save(self, path: str | Path) -> Path:
        """Persist tokenizer artifact to JSON without pickle or external binary formats."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "scratchlm-bpe-v1",
            "vocab_size": self.vocab_size,
            "pattern": self.pattern_str,
            "merges": [[left, right, merged] for (left, right), merged in self.merges.items()],
            "special_tokens": self.special_tokens,
            "fingerprint": self.fingerprint(),
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> ByteLevelBPETokenizer:
        """Load tokenizer from JSON file written by `save()`."""
        src_path = Path(path)
        payload = json.loads(src_path.read_text(encoding="utf-8"))
        if payload.get("format") != "scratchlm-bpe-v1":
            raise ValueError(f"Unsupported tokenizer format: {payload.get('format')}")
        merges: dict[tuple[int, int], int] = {
            (int(left), int(right)): int(merged) for left, right, merged in payload["merges"]
        }
        special_tokens: dict[str, int] = {
            str(k): int(v) for k, v in payload["special_tokens"].items()
        }
        tok = cls(
            merges=merges,
            special_tokens=special_tokens,
            pattern=str(payload["pattern"]),
        )
        expected_fp = payload.get("fingerprint")
        if expected_fp is not None and tok.fingerprint() != expected_fp:
            raise ValueError("Tokenizer fingerprint mismatch on load")
        return tok

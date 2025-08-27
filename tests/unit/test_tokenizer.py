"""Unit tests for the clean-room byte-level BPE tokenizer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scratchlm.tokenizer import ByteLevelBPETokenizer

pytestmark = pytest.mark.unit


def _sample_corpus() -> list[str]:
    return [
        "The Reserve Bank of India issued Master Direction RBI/2026-27/14 on liquidity.",
        "Banks shall maintain daily liquidity coverage ratio >= 100% effective April 1, 2026.",
        "SEBI circular SEBI/HO/IMD/DF3/CIR/P/2026/08 applies to mutual fund AMCs.",
        "Repeated text patterns: aaa aaaa abababab hello world! 1234567890\n\n\t  spacing.",
        "Devanagari sample: भारतीय रिजर्व बैंक परिपत्र लागू होता है।",
    ] * 6


def test_zero_tiktoken_dependency() -> None:
    tok = ByteLevelBPETokenizer.train(_sample_corpus(), vocab_size=320)
    assert tok.vocab_size <= 320
    assert "tiktoken" not in sys.modules


def test_train_and_roundtrip_ascii_unicode_whitespace() -> None:
    tok = ByteLevelBPETokenizer.train(_sample_corpus(), vocab_size=350)
    samples = [
        "",
        " ",
        "\n\t  \r\n",
        "RBI/2026-27/14 requires 100% reporting.",
        "भारतीय रिजर्व बैंक (RBI) — हिंदी + emoji 🚀 check!",
        "aaa" * 15,
    ]
    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        assert all(0 <= tid < tok.vocab_size for tid in ids)


def test_compression_beats_raw_bytes() -> None:
    docs = _sample_corpus()
    tok = ByteLevelBPETokenizer.train(docs, vocab_size=400)
    text = "The Reserve Bank of India issued Master Direction liquidity coverage ratio."
    raw_bytes = len(text.encode("utf-8"))
    tok_ids = tok.encode(text)
    assert len(tok_ids) < raw_bytes


def test_special_token_allowlist_and_bos_eos() -> None:
    tok = ByteLevelBPETokenizer.train(_sample_corpus(), vocab_size=320)
    raw_text = "hello <|bos|> world"
    safe_ids = tok.encode(raw_text, allowed_special="none")
    assert tok.bos_token_id not in safe_ids
    assert tok.decode(safe_ids) == raw_text

    allowed_ids = tok.encode(raw_text, allowed_special="all", add_bos=True, add_eos=True)
    assert tok.bos_token_id is not None
    assert tok.eos_token_id is not None
    assert allowed_ids[0] == tok.bos_token_id
    assert allowed_ids[-1] == tok.eos_token_id
    assert allowed_ids.count(tok.bos_token_id) == 2
    assert tok.decode(allowed_ids, skip_special_tokens=True) == "hello  world"


def test_deterministic_save_and_load(tmp_path: Path) -> None:
    tok1 = ByteLevelBPETokenizer.train(_sample_corpus(), vocab_size=340)
    tok2 = ByteLevelBPETokenizer.train(_sample_corpus(), vocab_size=340)
    assert tok1.fingerprint() == tok2.fingerprint()

    path = tok1.save(tmp_path / "bpe.json")
    loaded = ByteLevelBPETokenizer.load(path)
    assert loaded.fingerprint() == tok1.fingerprint()

    text = "SEBI mutual fund AMCs 2026 — भारतीय बाजार"
    assert loaded.encode(text) == tok1.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_token_byte_lengths_match_utf8_bytes() -> None:
    tok = ByteLevelBPETokenizer.train(_sample_corpus(), vocab_size=340)
    lengths = tok.token_byte_lengths()
    assert len(lengths) == tok.vocab_size
    assert lengths[tok.bos_token_id or 0] == 0
    assert lengths[tok.eos_token_id or 0] == 0
    text = "RBI/2026-27/14 हिंदी 🚀"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert sum(lengths[i] for i in ids) == len(text.encode("utf-8"))


def test_repeated_triple_merge_counts() -> None:
    tok = ByteLevelBPETokenizer.train(["aaaaa " * 20], vocab_size=265, min_pair_freq=2)
    ids = tok.encode("aaaaa")
    assert tok.decode(ids) == "aaaaa"
    assert len(ids) < 5


def test_vocab_size_validation_error() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        ByteLevelBPETokenizer.train(["abc"], vocab_size=200)

"""Hypothesis property tests for byte-level BPE round-trips and merge invariants."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scratchlm.tokenizer import ByteLevelBPETokenizer

pytestmark = pytest.mark.property

_BASE_CORPUS = [
    "Reserve Bank of India circular RBI/2026-27/01 with liquidity rules.",
    "SEBI master circular on portfolio managers and mutual fund AMCs.",
    "Numbers 12345 67890, punctuation !@#$%^&*(), newlines \n\r\t.",
    "Unicode: café, naïve, résumé, हिंदी, 日本語, 🚀✨.",
] * 4
_TOKENIZER = ByteLevelBPETokenizer.train(_BASE_CORPUS, vocab_size=340)


@settings(max_examples=100, deadline=None)
@given(text=st.text(max_size=256))
def test_arbitrary_unicode_roundtrip(text: str) -> None:
    ids = _TOKENIZER.encode(text, allowed_special="none")
    assert _TOKENIZER.decode(ids) == text
    byte_lengths = _TOKENIZER.token_byte_lengths()
    assert sum(byte_lengths[i] for i in ids) == len(text.encode("utf-8"))


@settings(max_examples=50, deadline=None)
@given(
    parts=st.lists(
        st.one_of(st.text(max_size=64), st.sampled_from(["<|bos|>", "<|eos|>", "<|pad|>"])),
        max_size=12,
    )
)
def test_mixed_special_tokens_roundtrip(parts: list[str]) -> None:
    combined = "".join(parts)
    ids = _TOKENIZER.encode(combined, allowed_special="all")
    assert _TOKENIZER.decode(ids, skip_special_tokens=False) == combined
    assert all(0 <= i < _TOKENIZER.vocab_size for i in ids)

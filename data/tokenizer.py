"""Minimal from-scratch tokenizer for lexicon words and definitions.

No pretrained tokenizer, no subword model: whitespace + punctuation splitting only.
Internal hyphens/apostrophes are kept as part of a token (e.g. "back-and-forth",
"earth's") since the dataset uses them inside single lexical items.
"""
from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*")


def normalize_text(text: str) -> str:
    """NFKC-normalize punctuation (folds curly quotes to straight ones) and lowercase."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")
    return text.lower().strip()


def tokenize(text: str) -> list[str]:
    """Tokenize normalized text into lowercase word tokens, dropping bare punctuation."""
    return _TOKEN_RE.findall(normalize_text(text))

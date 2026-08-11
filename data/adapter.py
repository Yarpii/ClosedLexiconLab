"""Adapter interface so alternative wordlists can be plugged in without touching
graph/training/model code, as long as they map word -> definition text somehow.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from data.loader import Entry, parse_lexicon_text


class LexiconSource(ABC):
    """Anything that can produce a de-duplicated list of (word, definition) entries."""

    @abstractmethod
    def load(self) -> list[Entry]:
        raise NotImplementedError


class PlainTextLexiconSource(LexiconSource):
    """`word = definition` plain-text files, one entry per logical line.

    This is the format of the shipped dataset (data/raw/knowledge-sample.txt). To plug
    in a different wordlist in the same format, just point this at another path -- no
    other code needs to change. A genuinely different file format (e.g. CSV, JSON)
    should be a new LexiconSource subclass, not a change to this one.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[Entry]:
        raw_text = self.path.read_text(encoding="utf-8")
        return parse_lexicon_text(raw_text)


DEFAULT_DATASET_PATH = Path(__file__).parent / "raw" / "knowledge-sample.txt"


def load_default_lexicon() -> list[Entry]:
    return PlainTextLexiconSource(DEFAULT_DATASET_PATH).load()

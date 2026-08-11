"""Directed definition graph construction.

Edge word -> dep exists iff `dep` is a token in `word`'s definition and `dep` is
itself a vocabulary entry (dep != word). Multi-occurrences within one definition
collapse to a single edge (this is a graph, not a bag-of-tokens count).
"""
from __future__ import annotations

from dataclasses import dataclass

from data.adapter import load_default_lexicon
from data.loader import Entry


@dataclass(frozen=True)
class LexiconGraph:
    words: tuple[str, ...]  # stable node ordering
    word_to_idx: dict[str, int]
    edges: tuple[tuple[int, int], ...]  # (src, dst) index pairs, deduplicated
    entries: dict[str, Entry]  # word -> Entry, for definition text/tokens downstream

    @property
    def n_nodes(self) -> int:
        return len(self.words)

    @property
    def n_edges(self) -> int:
        return len(self.edges)


def build_graph(entries: list[Entry] | None = None) -> LexiconGraph:
    if entries is None:
        entries = load_default_lexicon()

    words = tuple(sorted(e.word for e in entries))
    word_to_idx = {w: i for i, w in enumerate(words)}
    entry_by_word = {e.word: e for e in entries}

    edge_set: set[tuple[int, int]] = set()
    for entry in entries:
        src = word_to_idx[entry.word]
        for tok in entry.tokens:
            if tok == entry.word:
                continue
            dst = word_to_idx.get(tok)
            if dst is None:
                continue
            edge_set.add((src, dst))

    edges = tuple(sorted(edge_set))
    return LexiconGraph(
        words=words,
        word_to_idx=word_to_idx,
        edges=edges,
        entries=entry_by_word,
    )

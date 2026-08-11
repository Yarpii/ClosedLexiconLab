"""Token vocabulary for the from-scratch text encoder used in Experiment 2.

Includes every token that appears in any definition, plus every lexicon word itself
(so a word's own embedding and its appearance as a token elsewhere share one table).
No pretrained tokenizer or embedding is used anywhere -- this is just an index map.
"""
from __future__ import annotations

from dataclasses import dataclass

from data.loader import Entry

PAD_TOKEN = "<pad>"


@dataclass(frozen=True)
class TextVocab:
    token_to_idx: dict[str, int]
    idx_to_token: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.idx_to_token)

    @property
    def pad_idx(self) -> int:
        return self.token_to_idx[PAD_TOKEN]

    def encode(self, tokens: tuple[str, ...]) -> list[int]:
        return [self.token_to_idx[t] for t in tokens if t in self.token_to_idx]


def build_text_vocab(entries: list[Entry]) -> TextVocab:
    tokens: set[str] = {PAD_TOKEN}
    for entry in entries:
        tokens.add(entry.word)
        tokens.update(entry.tokens)
    ordered = [PAD_TOKEN] + sorted(tokens - {PAD_TOKEN})
    return TextVocab(token_to_idx={t: i for i, t in enumerate(ordered)}, idx_to_token=tuple(ordered))

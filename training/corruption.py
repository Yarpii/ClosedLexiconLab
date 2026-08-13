"""Definition corruption generator for Experiment 2 (consistency / corruption detection).

Reuses training/negatives.py's NegativeSampler for the "which replacement word" logic
at levels 3 (topologically-close neighbor) and 5 (degree/popularity-matched) so the
notion of "hard" is identical to Experiment 1's hard-structural / degree-aware
negatives rather than a separately invented heuristic (see PLAN.md).

A corrupted definition means "not the definition actually written for this word in
this dataset" -- not "semantically nonsensical". A structural-hard corruption in
particular may still read as a locally plausible sentence; that's the point of
including it as the hardest level.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from data.loader import Entry
from graph.build import LexiconGraph
from training.negatives import NegativeSampler

logger = logging.getLogger(__name__)

CORRUPTION_LEVELS = (
    "single_swap",
    "multi_swap",
    "neighbor_swap",
    "definition_swap",
    "structural_hard",
)


@dataclass(frozen=True)
class CorruptionExample:
    word_idx: int
    tokens: tuple[str, ...]
    level: str


class CorruptionGenerator:
    def __init__(
        self, g: LexiconGraph, sampler: NegativeSampler, seed: int,
        definition_pool: tuple[int, ...] | None = None,
    ):
        self.g = g
        self.sampler = sampler
        self.rng = random.Random(seed)
        self.definition_pool = definition_pool or tuple(range(g.n_nodes))
        if len(set(self.definition_pool)) < 2:
            raise ValueError("definition-swap pool must contain at least two different words")
        if any(idx < 0 or idx >= g.n_nodes for idx in self.definition_pool):
            raise ValueError("definition-swap pool contains an invalid word index")
        # word_idx -> token indices within that word's definition that are themselves
        # vocabulary entries (i.e. correspond to a graph edge word -> token).
        self._dependency_positions: dict[int, list[int]] = {}
        for word, entry in g.entries.items():
            widx = g.word_to_idx[word]
            positions = [i for i, tok in enumerate(entry.tokens) if tok in g.word_to_idx and tok != word]
            self._dependency_positions[widx] = positions

    def _entry(self, word_idx: int) -> Entry:
        return self.g.entries[self.g.words[word_idx]]

    def _dependency_token_positions(self, word_idx: int) -> list[int]:
        positions = self._dependency_positions.get(word_idx, [])
        if positions:
            return positions
        entry = self._entry(word_idx)
        logger.warning(
            "corruption: %r has no dependency tokens in its definition; falling back "
            "to corrupting the last token position",
            self.g.words[word_idx],
        )
        return [len(entry.tokens) - 1] if entry.tokens else []

    def _replace_token(self, tokens: tuple[str, ...], pos: int, new_word_idx: int) -> tuple[str, ...]:
        new_tokens = list(tokens)
        new_tokens[pos] = self.g.words[new_word_idx]
        return tuple(new_tokens)

    def single_swap(self, word_idx: int) -> tuple[str, ...]:
        entry = self._entry(word_idx)
        positions = self._dependency_token_positions(word_idx)
        pos = self.rng.choice(positions)
        original_tok = entry.tokens[pos]
        original_idx = self.g.word_to_idx.get(original_tok, word_idx)
        replacement = self.sampler.easy_negative(word_idx)
        if replacement is None:
            replacement = original_idx
        return self._replace_token(entry.tokens, pos, replacement)

    def multi_swap(self, word_idx: int) -> tuple[str, ...]:
        entry = self._entry(word_idx)
        positions = self._dependency_token_positions(word_idx)
        if len(positions) < 2:
            positions = list(range(min(2, len(entry.tokens)))) or positions
        tokens = entry.tokens
        for pos in positions:
            replacement = self.sampler.easy_negative(word_idx)
            if replacement is not None:
                tokens = self._replace_token(tokens, pos, replacement)
        return tokens

    def neighbor_swap(self, word_idx: int) -> tuple[str, ...]:
        entry = self._entry(word_idx)
        positions = self._dependency_token_positions(word_idx)
        pos = self.rng.choice(positions)
        original_tok = entry.tokens[pos]
        original_idx = self.g.word_to_idx.get(original_tok, word_idx)
        replacement = self.sampler.hard_structural_negative(word_idx, original_idx)
        if replacement is None:
            replacement = original_idx
        return self._replace_token(entry.tokens, pos, replacement)

    def structural_hard(self, word_idx: int) -> tuple[str, ...]:
        entry = self._entry(word_idx)
        positions = self._dependency_token_positions(word_idx)
        pos = self.rng.choice(positions)
        original_tok = entry.tokens[pos]
        original_idx = self.g.word_to_idx.get(original_tok, word_idx)
        replacement = self.sampler.degree_aware_negative(word_idx, original_idx)
        if replacement is None:
            replacement = original_idx
        return self._replace_token(entry.tokens, pos, replacement)

    def definition_swap(self, word_idx: int) -> tuple[str, ...]:
        """Borrow another word's definition from this generator's split-local pool."""
        other_idx = self.rng.choice(self.definition_pool)
        while other_idx == word_idx:
            other_idx = self.rng.choice(self.definition_pool)
        other_entry = self._entry(other_idx)
        return other_entry.tokens

    def corrupt(self, word_idx: int, level: str) -> tuple[str, ...]:
        if level == "single_swap":
            return self.single_swap(word_idx)
        if level == "multi_swap":
            return self.multi_swap(word_idx)
        if level == "neighbor_swap":
            return self.neighbor_swap(word_idx)
        if level == "definition_swap":
            return self.definition_swap(word_idx)
        if level == "structural_hard":
            return self.structural_hard(word_idx)
        raise ValueError(f"unknown corruption level: {level!r}")

    def generate(self, word_indices: list[int], levels: tuple[str, ...] = CORRUPTION_LEVELS) -> list[CorruptionExample]:
        examples = []
        for widx in word_indices:
            for level in levels:
                tokens = self.corrupt(widx, level)
                examples.append(CorruptionExample(word_idx=widx, tokens=tokens, level=level))
        return examples

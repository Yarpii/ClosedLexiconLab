"""Leak-free incoming-definition context construction."""
from __future__ import annotations

from data.text_vocab import TextVocab
from graph.build import LexiconGraph


def build_incoming_contexts(
    g: LexiconGraph,
    vocab: TextVocab,
    source_words: tuple[int, ...],
    max_definitions: int = 8,
    max_tokens: int = 128,
) -> tuple[dict[int, list[int]], dict]:
    if max_definitions < 1 or max_tokens < 1:
        raise ValueError("context limits must be positive")
    mentions: dict[int, list[tuple[str, ...]]] = {idx: [] for idx in range(g.n_nodes)}
    source_set = set(source_words)
    for source_idx in sorted(source_set):
        source_word = g.words[source_idx]
        tokens = g.entries[source_word].tokens
        targets = {
            g.word_to_idx[token]
            for token in tokens
            if token in g.word_to_idx and token != source_word
        }
        for target_idx in targets:
            if len(mentions[target_idx]) < max_definitions:
                # Remove the target itself: its atomic embedding must not become a
                # back door into an otherwise context-derived representation.
                target_word = g.words[target_idx]
                mentions[target_idx].append(tuple(token for token in tokens if token != target_word))

    contexts: dict[int, list[int]] = {}
    counts = []
    for target_idx, definitions in mentions.items():
        flattened = [token for definition in definitions for token in definition]
        encoded = vocab.encode(tuple(flattened))[:max_tokens]
        if encoded:
            contexts[vocab.token_to_idx[g.words[target_idx]]] = encoded
        counts.append(len(definitions))
    return contexts, {
        "source_scope": "train definitions only",
        "own_definition_excluded": True,
        "target_token_removed_from_context": True,
        "max_definitions": max_definitions,
        "max_tokens": max_tokens,
        "n_targets_with_context": sum(count > 0 for count in counts),
        "n_targets_without_context": sum(count == 0 for count in counts),
    }

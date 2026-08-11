"""Per-corruption-level evaluation for the definition consistency model."""
from __future__ import annotations

import torch

from data.text_vocab import TextVocab
from graph.build import LexiconGraph
from models.corruption_model import CorruptionDetector, pad_token_batch
from training.corruption import CorruptionGenerator
from training.metrics import binary_classification_metrics


def evaluate_corruption_detector(
    model: CorruptionDetector,
    g: LexiconGraph,
    vocab: TextVocab,
    words: tuple[int, ...],
    generator: CorruptionGenerator,
    levels: tuple[str, ...],
    device: torch.device,
) -> dict:
    model.eval()
    results: dict[str, dict] = {}
    pooled_pos, pooled_neg = [], []

    # positives are shared across all levels' classification sets (real definitions).
    pos_word_ids = [vocab.token_to_idx[g.words[w]] for w in words]
    pos_token_lists = [vocab.encode(g.entries[g.words[w]].tokens) for w in words]

    for level in levels:
        neg_token_lists = [vocab.encode(generator.corrupt(w, level)) for w in words]
        word_ids = pos_word_ids + pos_word_ids
        token_lists = pos_token_lists + neg_token_lists
        labels = [1] * len(words) + [0] * len(words)

        word_t = torch.tensor(word_ids, dtype=torch.long, device=device)
        padded, lengths = pad_token_batch(token_lists, vocab.pad_idx, device=device)
        with torch.no_grad():
            logits = model(word_t, padded, lengths).cpu().numpy()

        cls_metrics = binary_classification_metrics(logits, labels)
        results[level] = {"classification": cls_metrics.to_dict(), "n_words": len(words)}
        pooled_pos.extend(logits[: len(words)].tolist())
        pooled_neg.extend(logits[len(words) :].tolist())

    if pooled_pos:
        pooled_metrics = binary_classification_metrics(
            pooled_pos + pooled_neg, [1] * len(pooled_pos) + [0] * len(pooled_neg)
        )
        results["pooled_all_levels"] = {"classification": pooled_metrics.to_dict(), "n_words": len(words)}

    return results

"""Shared evaluation routine for link-prediction models (baselines, embeddings, GNN).

Reports classification (ROC-AUC/PR-AUC) and ranking (MRR/Hits@K) metrics **per negative
difficulty level separately**, plus one "pooled" view mixing all levels together, per
the project requirement that a model doing well only on easy negatives must not be able
to hide behind an aggregate number.
"""
from __future__ import annotations

from typing import Callable

from training.metrics import binary_classification_metrics, compute_ranking_metrics
from training.negatives import NegativeSampler

ScoreFn = Callable[[list[tuple[int, int]]], list[float]]


def evaluate_link_prediction(
    score_fn: ScoreFn,
    test_edges: tuple[tuple[int, int], ...],
    sampler: NegativeSampler,
    levels: tuple[str, ...],
    pool_size: int = 49,
) -> dict:
    per_level: dict[str, dict] = {}
    pooled_pos_scores: list[float] = []
    pooled_neg_scores: list[float] = []

    for level in levels:
        pairs: list[tuple[int, int]] = []
        query_slices: list[tuple[int, list[int]]] = []
        for u, v in test_edges:
            pos_idx = len(pairs)
            pairs.append((u, v))
            neg_indices: list[int] = []
            seen: set[int] = set()
            tries = 0
            while len(neg_indices) < pool_size and tries < pool_size * 5:
                tries += 1
                cand = sampler.sample(u, v, level)
                if cand is not None and cand not in seen:
                    seen.add(cand)
                    neg_indices.append(len(pairs))
                    pairs.append((u, cand))
            query_slices.append((pos_idx, neg_indices))

        if not pairs:
            per_level[level] = {"classification": None, "ranking": None, "n_test_edges": 0}
            continue

        scores = score_fn(pairs)
        pos_scores = [scores[p] for p, _ in query_slices]
        neg_score_lists = [[scores[i] for i in negs] for _, negs in query_slices]
        flat_neg_scores = [s for lst in neg_score_lists for s in lst]

        cls_scores = pos_scores + flat_neg_scores
        cls_labels = [1] * len(pos_scores) + [0] * len(flat_neg_scores)
        cls_metrics = binary_classification_metrics(cls_scores, cls_labels)
        rank_metrics = compute_ranking_metrics(pos_scores, neg_score_lists)

        per_level[level] = {
            "classification": cls_metrics.to_dict(),
            "ranking": rank_metrics.to_dict(),
            "n_test_edges": len(test_edges),
        }
        pooled_pos_scores.extend(pos_scores)
        pooled_neg_scores.extend(flat_neg_scores)

    if pooled_pos_scores:
        pooled_cls = binary_classification_metrics(
            pooled_pos_scores + pooled_neg_scores,
            [1] * len(pooled_pos_scores) + [0] * len(pooled_neg_scores),
        )
        per_level["pooled_all_levels"] = {
            "classification": pooled_cls.to_dict(),
            "ranking": None,  # ranking pooled across heterogeneous candidate pools isn't well-defined
            "n_test_edges": len(test_edges),
        }

    return per_level

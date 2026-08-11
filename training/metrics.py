"""Metrics for edge reconstruction / link prediction and corruption detection.

Accuracy alone is not reported anywhere (class imbalance + easy negatives make it
uninformative on its own) -- see README. Ranking metrics (MRR, Hits@K) are the primary
signal; ROC-AUC/PR-AUC are reported per negative/corruption level as a secondary,
threshold-free classification view.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class ClassificationMetrics:
    roc_auc: float
    pr_auc: float
    n_pos: int
    n_neg: int

    def to_dict(self) -> dict:
        return asdict(self)


def binary_classification_metrics(scores, labels) -> ClassificationMetrics:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    if n_pos == 0 or n_neg == 0:
        # Degenerate: AUC is undefined with only one class present. Reported as NaN,
        # never silently dropped or replaced with a placeholder value.
        return ClassificationMetrics(roc_auc=float("nan"), pr_auc=float("nan"), n_pos=n_pos, n_neg=n_neg)
    roc = float(roc_auc_score(labels, scores))
    pr = float(average_precision_score(labels, scores))
    return ClassificationMetrics(roc_auc=roc, pr_auc=pr, n_pos=n_pos, n_neg=n_neg)


@dataclass(frozen=True)
class RankingMetrics:
    mrr: float
    hits_at_1: float
    hits_at_5: float
    hits_at_10: float
    precision_at_10: float
    recall_at_10: float
    n_queries: int

    def to_dict(self) -> dict:
        return asdict(self)


def _rank_of_true(true_score: float, negative_scores: list[float]) -> float:
    """1-indexed rank of the true score among true+negatives, higher score = better
    rank. Ties get the average-rank treatment (standard in ranking evaluation)."""
    negative_scores = np.asarray(negative_scores, dtype=float)
    higher = int((negative_scores > true_score).sum())
    equal = int((negative_scores == true_score).sum())
    return higher + (equal / 2.0) + 1.0


def compute_ranking_metrics(
    true_scores: list[float], negative_score_lists: list[list[float]], ks: tuple[int, ...] = (1, 5, 10)
) -> RankingMetrics:
    assert len(true_scores) == len(negative_score_lists)
    ranks = [_rank_of_true(t, negs) for t, negs in zip(true_scores, negative_score_lists)]
    ranks = np.asarray(ranks, dtype=float)
    mrr = float(np.mean(1.0 / ranks))
    hits = {k: float(np.mean(ranks <= k)) for k in ks}
    # Single relevant item per query: recall@10 == hits@10, precision@10 == hits@10 / 10.
    return RankingMetrics(
        mrr=mrr,
        hits_at_1=hits.get(1, float("nan")),
        hits_at_5=hits.get(5, float("nan")),
        hits_at_10=hits.get(10, float("nan")),
        precision_at_10=hits.get(10, float("nan")) / 10.0,
        recall_at_10=hits.get(10, float("nan")),
        n_queries=len(ranks),
    )


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))

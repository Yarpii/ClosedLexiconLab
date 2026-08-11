"""Generic training loop for any model exposing encode(x, src, dst, n_nodes) and
score_pairs(h, pair_src, pair_dst) -- both models/gnn.DirectedGraphSAGELinkPredictor
and models/embeddings.NodeEmbeddingScorer implement this interface.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn

from training.metrics import binary_classification_metrics
from training.negatives import NegativeSampler
from training.utils import EarlyStopping, save_checkpoint

logger = logging.getLogger(__name__)


def _build_labeled_pairs(
    positives: tuple[tuple[int, int], ...], sampler: NegativeSampler, levels: tuple[str, ...]
) -> tuple[list[tuple[int, int]], list[int]]:
    """positives + one freshly-sampled negative per level, as (pairs, labels).

    Called once (and cached) to build the validation set for stable early stopping,
    and once per epoch (fresh negatives each time, via the sampler's own advancing
    RNG state) to build the training batch.
    """
    pairs: list[tuple[int, int]] = [(u, v) for u, v in positives]
    labels: list[int] = [1] * len(positives)
    for level in levels:
        for u, v in positives:
            neg = sampler.sample(u, v, level)
            if neg is not None:
                pairs.append((u, neg))
                labels.append(0)
    return pairs, labels


def train_link_predictor(
    model: nn.Module,
    x: torch.Tensor,
    train_src: torch.Tensor,
    train_dst: torch.Tensor,
    train_edges: tuple[tuple[int, int], ...],
    val_edges: tuple[tuple[int, int], ...],
    sampler: NegativeSampler,
    n_nodes: int,
    device: torch.device,
    train_levels: tuple[str, ...],
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    checkpoint_path: str,
) -> dict:
    model = model.to(device)
    x = x.to(device)
    train_src, train_dst = train_src.to(device), train_dst.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(patience=patience)

    val_pairs, val_labels = _build_labeled_pairs(val_edges, sampler, train_levels)
    val_src = torch.tensor([p[0] for p in val_pairs], dtype=torch.long, device=device)
    val_dst = torch.tensor([p[1] for p in val_pairs], dtype=torch.long, device=device)
    val_labels_t = torch.tensor(val_labels, dtype=torch.float32, device=device)

    history = []
    final_epoch = 0
    for epoch in range(max_epochs):
        final_epoch = epoch
        model.train()
        train_pairs, train_labels = _build_labeled_pairs(train_edges, sampler, train_levels)
        batch_src = torch.tensor([p[0] for p in train_pairs], dtype=torch.long, device=device)
        batch_dst = torch.tensor([p[1] for p in train_pairs], dtype=torch.long, device=device)
        batch_labels = torch.tensor(train_labels, dtype=torch.float32, device=device)

        optimizer.zero_grad()
        h = model.encode(x, train_src, train_dst, n_nodes)
        scores = model.score_pairs(h, batch_src, batch_dst)
        loss = loss_fn(scores, batch_labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            h_eval = model.encode(x, train_src, train_dst, n_nodes)
            val_scores = model.score_pairs(h_eval, val_src, val_dst)
            val_loss = loss_fn(val_scores, val_labels_t).item()
            val_metrics = binary_classification_metrics(
                val_scores.cpu().numpy(), val_labels_t.cpu().numpy().astype(int)
            )
        history.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss, "val_roc_auc": val_metrics.roc_auc})

        is_best = stopper.step(val_metrics.roc_auc)
        if is_best:
            save_checkpoint(model, checkpoint_path)
        if stopper.should_stop:
            logger.info("early stopping at epoch %d (best val ROC-AUC=%.4f)", epoch, stopper.best_score)
            break

    return {
        "n_epochs_trained": final_epoch + 1,
        "best_val_roc_auc": stopper.best_score,
        "history_tail": history[-5:],
    }

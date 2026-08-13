"""Training loop for the definition consistency / corruption detection model
(models/corruption_model.CorruptionDetector). Mirrors training/train_loops.py's
structure (fresh negatives/corruptions each epoch, fixed val set, early stopping,
checkpointing) but for the (word, definition-tokens) input format instead of edges.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.text_vocab import TextVocab
from graph.build import LexiconGraph
from models.corruption_model import CorruptionDetector, pad_token_batch
from training.corruption import CorruptionGenerator
from training.metrics import binary_classification_metrics
from training.utils import EarlyStopping, save_checkpoint

logger = logging.getLogger(__name__)


def pairwise_logistic_loss(positive_scores: torch.Tensor, negative_scores: torch.Tensor) -> torch.Tensor:
    """Stable ``-log(sigmoid(pos-neg))`` ranking loss."""
    if positive_scores.shape != negative_scores.shape:
        raise ValueError("positive and negative score tensors must have the same shape")
    return F.softplus(-(positive_scores - negative_scores)).mean()


def _build_examples(
    g: LexiconGraph, vocab: TextVocab, words: tuple[int, ...], generator: CorruptionGenerator, levels: tuple[str, ...]
) -> tuple[list[int], list[list[int]], list[int]]:
    word_ids: list[int] = []
    token_id_lists: list[list[int]] = []
    labels: list[int] = []
    for widx in words:
        word_str = g.words[widx]
        real_tokens = g.entries[word_str].tokens
        word_ids.append(vocab.token_to_idx[word_str])
        token_id_lists.append(vocab.encode(real_tokens))
        labels.append(1)
        for level in levels:
            corrupted_tokens = generator.corrupt(widx, level)
            word_ids.append(vocab.token_to_idx[word_str])
            token_id_lists.append(vocab.encode(corrupted_tokens))
            labels.append(0)
    return word_ids, token_id_lists, labels


def _build_pairs(
    g: LexiconGraph, vocab: TextVocab, words: tuple[int, ...],
    generator: CorruptionGenerator, levels: tuple[str, ...],
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    word_ids, positive_tokens, negative_tokens = [], [], []
    for widx in words:
        word = g.words[widx]
        own = vocab.encode(g.entries[word].tokens)
        for level in levels:
            word_ids.append(vocab.token_to_idx[word])
            positive_tokens.append(own)
            negative_tokens.append(vocab.encode(generator.corrupt(widx, level)))
    return word_ids, positive_tokens, negative_tokens


def train_corruption_detector(
    model: CorruptionDetector,
    g: LexiconGraph,
    vocab: TextVocab,
    train_words: tuple[int, ...],
    val_words: tuple[int, ...],
    generator: CorruptionGenerator,
    val_generator: CorruptionGenerator | None,
    device: torch.device,
    train_levels: tuple[str, ...],
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    checkpoint_path: str,
    objective: str = "bce",
) -> dict:
    if objective not in {"bce", "pairwise"}:
        raise ValueError(f"unknown corruption objective: {objective!r}")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(patience=patience)

    # Validation must not advance the training corruption stream.
    val_generator = val_generator or generator
    val_word_ids, val_token_lists, val_labels = _build_examples(
        g, vocab, val_words, val_generator, train_levels
    )
    val_word_t = torch.tensor(val_word_ids, dtype=torch.long, device=device)
    val_padded, val_lengths = pad_token_batch(val_token_lists, vocab.pad_idx, device=device)
    val_labels_t = torch.tensor(val_labels, dtype=torch.float32, device=device)

    history = []
    final_epoch = 0
    for epoch in range(max_epochs):
        final_epoch = epoch
        model.train()
        optimizer.zero_grad()
        if objective == "bce":
            tr_word_ids, tr_token_lists, tr_labels = _build_examples(
                g, vocab, train_words, generator, train_levels
            )
            tr_word_t = torch.tensor(tr_word_ids, dtype=torch.long, device=device)
            tr_padded, tr_lengths = pad_token_batch(tr_token_lists, vocab.pad_idx, device=device)
            tr_labels_t = torch.tensor(tr_labels, dtype=torch.float32, device=device)
            logits = model(tr_word_t, tr_padded, tr_lengths)
            loss = loss_fn(logits, tr_labels_t)
        else:
            tr_word_ids, tr_pos_lists, tr_neg_lists = _build_pairs(
                g, vocab, train_words, generator, train_levels
            )
            tr_word_t = torch.tensor(tr_word_ids, dtype=torch.long, device=device)
            pos_padded, pos_lengths = pad_token_batch(tr_pos_lists, vocab.pad_idx, device=device)
            neg_padded, neg_lengths = pad_token_batch(tr_neg_lists, vocab.pad_idx, device=device)
            pos_logits = model(tr_word_t, pos_padded, pos_lengths)
            neg_logits = model(tr_word_t, neg_padded, neg_lengths)
            loss = pairwise_logistic_loss(pos_logits, neg_logits)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_word_t, val_padded, val_lengths)
            val_loss = loss_fn(val_logits, val_labels_t).item()
            val_metrics = binary_classification_metrics(
                val_logits.cpu().numpy(), val_labels_t.cpu().numpy().astype(int)
            )
        history.append(
            {"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss, "val_roc_auc": val_metrics.roc_auc}
        )

        is_best = stopper.step(val_metrics.roc_auc)
        if is_best:
            save_checkpoint(model, checkpoint_path)
        if stopper.should_stop:
            logger.info("early stopping at epoch %d (best val ROC-AUC=%.4f)", epoch, stopper.best_score)
            break

    return {
        "n_epochs_trained": final_epoch + 1,
        "best_val_roc_auc": stopper.best_score,
        "objective": objective,
        "history": history,
        "history_tail": history[-5:],
    }

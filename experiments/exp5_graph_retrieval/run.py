"""Train directed graph target encoders and evaluate definition retrieval."""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import load_word_split
from graph.build import build_graph
from models.corruption_model import GraphContextCorruptionDetector, pad_token_batch
from training.config import load_config
from training.corruption import CorruptionGenerator
from training.corruption_eval import evaluate_corruption_detector
from training.corruption_train_loop import _build_examples, train_corruption_detector
from training.metrics import binary_classification_metrics, compute_ranking_metrics
from training.negatives import NegativeSampler
from training.splits import induced_subgraph_edges
from training.utils import EarlyStopping, get_device, load_checkpoint, run_metadata, save_checkpoint, save_json_result, set_seed

logger = logging.getLogger(__name__)


def visible_reference_edges(g, train_words):
    """References revealed by train definitions; held-out definitions stay hidden."""
    allowed_sources = set(train_words)
    return tuple(edge for edge in g.edges if edge[0] in allowed_sources)


def _generator(g, train_words, pool, seed, stream):
    stream_seed = seed + stream * 1_000_000
    edges = induced_subgraph_edges(g, set(train_words))
    return CorruptionGenerator(
        g, NegativeSampler(g, edges, g.edges, seed=stream_seed), seed=stream_seed,
        definition_pool=pool,
    )


def evaluate_retrieval(model, g, vocab, test_words, device, seed, n_negatives=49):
    rng = random.Random(seed + 20_000_000)
    pool = list(test_words)
    true_scores, negative_scores = [], []
    batch_word_ids, batch_definitions, slices = [], [], []
    for target in test_words:
        candidates = [idx for idx in pool if idx != target]
        negatives = rng.sample(candidates, min(n_negatives, len(candidates)))
        start = len(batch_word_ids)
        for definition_owner in [target] + negatives:
            batch_word_ids.append(vocab.token_to_idx[g.words[target]])
            batch_definitions.append(vocab.encode(g.entries[g.words[definition_owner]].tokens))
        slices.append((start, len(negatives)))
    word_t = torch.tensor(batch_word_ids, dtype=torch.long, device=device)
    padded, lengths = pad_token_batch(batch_definitions, vocab.pad_idx, device=device)
    model.eval()
    with torch.no_grad():
        scores = model(word_t, padded, lengths).cpu().tolist()
    for start, count in slices:
        true_scores.append(scores[start])
        negative_scores.append(scores[start + 1:start + 1 + count])
    return compute_ranking_metrics(true_scores, negative_scores).to_dict()


def _definition_batch(g, vocab, words, device):
    return pad_token_batch(
        [vocab.encode(g.entries[g.words[idx]].tokens) for idx in words],
        vocab.pad_idx, device=device,
    )


def train_infonce(model, g, vocab, train_words, val_words, device, cfg, checkpoint):
    """Full in-split retrieval: each word ranks its definition over every other one."""
    model = model.to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    train_word_ids = torch.tensor(
        [vocab.token_to_idx[g.words[idx]] for idx in train_words], dtype=torch.long, device=device
    )
    val_word_ids = torch.tensor(
        [vocab.token_to_idx[g.words[idx]] for idx in val_words], dtype=torch.long, device=device
    )
    train_defs, train_lengths = _definition_batch(g, vocab, train_words, device)
    val_defs, val_lengths = _definition_batch(g, vocab, val_words, device)
    train_labels = torch.arange(len(train_words), device=device)
    val_labels = torch.arange(len(val_words), device=device)
    stopper, history = EarlyStopping(patience=cfg["patience"]), []
    for epoch in range(cfg["max_epochs"]):
        model.train()
        optimizer.zero_grad()
        word_repr = F.normalize(model.encode_words(train_word_ids), dim=-1)
        def_repr = F.normalize(model.encode_definition(train_defs, train_lengths), dim=-1)
        logits = model.logit_scale.exp().clamp(max=100.0) * word_repr @ def_repr.T
        loss = F.cross_entropy(logits, train_labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_words_repr = F.normalize(model.encode_words(val_word_ids), dim=-1)
            val_defs_repr = F.normalize(model.encode_definition(val_defs, val_lengths), dim=-1)
            val_logits = model.logit_scale.exp().clamp(max=100.0) * val_words_repr @ val_defs_repr.T
            val_loss = F.cross_entropy(val_logits, val_labels).item()
            order = torch.argsort(val_logits, dim=1, descending=True)
            ranks = (order == val_labels[:, None]).nonzero()[:, 1].float() + 1.0
            val_mrr = float(torch.mean(1.0 / ranks).item())
        history.append({
            "epoch": epoch, "train_loss": float(loss.item()), "val_loss": val_loss,
            "val_roc_auc": val_mrr, "val_mrr": val_mrr,
        })
        if stopper.step(val_mrr):
            save_checkpoint(model, checkpoint)
        if stopper.should_stop:
            logger.info("InfoNCE early stopping at epoch %d (best val MRR=%.4f)", epoch, stopper.best_score)
            break
    return {
        "n_epochs_trained": len(history), "best_val_mrr": stopper.best_score,
        "objective": "full_in_split_infonce", "history": history,
        "history_tail": history[-5:],
    }


def retrieval_pair_accuracy(logits: torch.Tensor) -> float:
    """Fraction of off-diagonal definitions ranked below each row's true diagonal."""
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1] or logits.shape[0] < 2:
        raise ValueError("retrieval logits must be a square matrix with at least two rows")
    diagonal = torch.diagonal(logits)[:, None]
    mask = ~torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    return float((diagonal > logits)[mask].float().mean().item())


def train_joint(
    model, g, vocab, train_words, val_words, train_generator, val_generator,
    device, cfg, levels, checkpoint, infonce_weight,
):
    """Preserve corruption detection while learning global definition retrieval."""
    model = model.to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    train_ids = torch.tensor(
        [vocab.token_to_idx[g.words[idx]] for idx in train_words], dtype=torch.long, device=device
    )
    val_ids = torch.tensor(
        [vocab.token_to_idx[g.words[idx]] for idx in val_words], dtype=torch.long, device=device
    )
    train_defs, train_lengths = _definition_batch(g, vocab, train_words, device)
    val_defs, val_lengths = _definition_batch(g, vocab, val_words, device)
    retrieval_labels = torch.arange(len(train_words), device=device)

    val_word_ids, val_token_lists, val_labels = _build_examples(
        g, vocab, val_words, val_generator, levels
    )
    val_word_t = torch.tensor(val_word_ids, dtype=torch.long, device=device)
    val_padded, val_example_lengths = pad_token_batch(val_token_lists, vocab.pad_idx, device=device)
    val_labels_t = torch.tensor(val_labels, dtype=torch.float32, device=device)
    stopper, history = EarlyStopping(patience=cfg["patience"]), []

    for epoch in range(cfg["max_epochs"]):
        model.train()
        tr_word_ids, tr_token_lists, tr_labels = _build_examples(
            g, vocab, train_words, train_generator, levels
        )
        tr_word_t = torch.tensor(tr_word_ids, dtype=torch.long, device=device)
        tr_padded, tr_example_lengths = pad_token_batch(tr_token_lists, vocab.pad_idx, device=device)
        tr_labels_t = torch.tensor(tr_labels, dtype=torch.float32, device=device)
        optimizer.zero_grad()
        corruption_logits = model(tr_word_t, tr_padded, tr_example_lengths)
        bce_loss = loss_fn(corruption_logits, tr_labels_t)
        word_repr = F.normalize(model.encode_words(train_ids), dim=-1)
        def_repr = F.normalize(model.encode_definition(train_defs, train_lengths), dim=-1)
        retrieval_logits = model.logit_scale.exp().clamp(max=100.0) * word_repr @ def_repr.T
        infonce_loss = F.cross_entropy(retrieval_logits, retrieval_labels)
        loss = bce_loss + infonce_weight * infonce_loss
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_word_t, val_padded, val_example_lengths)
            val_loss = loss_fn(val_logits, val_labels_t).item()
            val_auc = binary_classification_metrics(
                val_logits.cpu().numpy(), val_labels_t.cpu().numpy().astype(int)
            ).roc_auc
            val_word_repr = F.normalize(model.encode_words(val_ids), dim=-1)
            val_def_repr = F.normalize(model.encode_definition(val_defs, val_lengths), dim=-1)
            val_retrieval_logits = model.logit_scale.exp().clamp(max=100.0) * val_word_repr @ val_def_repr.T
            val_pair_accuracy = retrieval_pair_accuracy(val_retrieval_logits)
            composite = (val_auc + val_pair_accuracy) / 2.0
        history.append({
            "epoch": epoch, "train_loss": float(loss.item()), "train_bce_loss": float(bce_loss.item()),
            "train_infonce_loss": float(infonce_loss.item()), "val_loss": val_loss,
            "val_corruption_roc_auc": val_auc, "val_retrieval_pair_accuracy": val_pair_accuracy,
            "val_roc_auc": composite, "val_composite": composite,
        })
        if stopper.step(composite):
            save_checkpoint(model, checkpoint)
        if stopper.should_stop:
            logger.info("joint early stopping at epoch %d (best composite=%.4f)", epoch, stopper.best_score)
            break
    return {
        "n_epochs_trained": len(history), "best_val_composite": stopper.best_score,
        "objective": "bce_plus_infonce", "infonce_weight": infonce_weight,
        "history": history, "history_tail": history[-5:],
    }


def run_cell(g, vocab, config, cell, seed, device):
    set_seed(seed)
    split = load_word_split(g, Path(config["paths"]["splits_dir"]) / f"exp2_seed{seed}.json")
    visible = visible_reference_edges(g, split["train"])
    word_strings = {vocab.token_to_idx[word]: word for word in g.words}
    graph_word_ids = [vocab.token_to_idx[word] for word in g.words]
    cfg = config["model"]
    model = GraphContextCorruptionDetector(
        vocab, word_strings, graph_word_ids, visible,
        dim=cfg["dim"], dropout=cfg["dropout"], n_layers=cfg["n_layers"],
        matching_head=cell["matching_head"],
    )
    checkpoint = Path(config["paths"]["checkpoints_dir"]) / cell["name"] / f"seed{seed}.pt"
    if cell["objective"] == "infonce":
        training = train_infonce(
            model, g, vocab, split["train"], split["val"], device, cfg, checkpoint
        )
    elif cell["objective"] == "joint":
        training = train_joint(
            model, g, vocab, split["train"], split["val"],
            _generator(g, split["train"], split["train"], seed, 0),
            _generator(g, split["train"], split["val"], seed, 1), device, cfg,
            tuple(config["corruption"]["train_levels"]), checkpoint,
            cell["infonce_weight"],
        )
    else:
        training = train_corruption_detector(
            model, g, vocab, split["train"], split["val"],
            _generator(g, split["train"], split["train"], seed, 0),
            _generator(g, split["train"], split["val"], seed, 1), device,
            tuple(config["corruption"]["train_levels"]), lr=cfg["lr"],
            weight_decay=cfg["weight_decay"], max_epochs=cfg["max_epochs"],
            patience=cfg["patience"], checkpoint_path=str(checkpoint),
            objective=cell["objective"],
        )
    load_checkpoint(model, checkpoint, device)
    results = evaluate_corruption_detector(
        model, g, vocab, split["test"],
        _generator(g, split["train"], split["test"], seed, 2),
        tuple(config["corruption"]["eval_levels"]), device,
    )
    retrieval = evaluate_retrieval(
        model, g, vocab, split["test"], device, seed,
        config["evaluation"]["retrieval_negatives"],
    )
    incoming = {idx: 0 for idx in split["test"]}
    for _, dst in visible:
        if dst in incoming:
            incoming[dst] += 1
    return {
        **run_metadata(seed, config), "cell": cell,
        "protocol": "held-out definitions hidden; directed edges sourced by train definitions only",
        "visible_reference_edges": len(visible),
        "test_incoming_context": {
            "zero": sum(value == 0 for value in incoming.values()),
            "mean": float(np.mean(list(incoming.values()))),
        },
        "training": training, "results": results, "retrieval": retrieval,
        "param_count": model.n_parameters(),
    }


def aggregate(outputs, cells, seeds):
    result = {"seeds": seeds, "cells": {}}
    for cell in cells:
        rows = [row for row in outputs if row["cell"]["name"] == cell["name"]]
        levels = {}
        for level in rows[0]["results"]:
            levels[level] = {}
            for metric in ("roc_auc", "pr_auc"):
                values = [row["results"][level]["classification"][metric] for row in rows]
                levels[level][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        retrieval = {}
        for metric in ("mrr", "hits_at_1", "hits_at_5", "hits_at_10"):
            values = [row["retrieval"][metric] for row in rows]
            retrieval[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        result["cells"][cell["name"]] = {
            "matching_head": cell["matching_head"], "objective": cell["objective"],
            "param_count": rows[0]["param_count"], "levels": levels, "retrieval": retrieval,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp5_graph_retrieval/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--cells", nargs="+", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config, device = load_config(args.config), get_device()
    seeds = args.seeds or config["seeds"]
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    outputs = []
    selected_cells = [cell for cell in config["cells"] if args.cells is None or cell["name"] in args.cells]
    if not selected_cells:
        raise ValueError("no configured cells selected")
    for cell in selected_cells:
        for seed in seeds:
            logger.info("=== graph retrieval %s seed %d ===", cell["name"], seed)
            row = run_cell(g, vocab, config, cell, seed, device)
            outputs.append(row)
            save_json_result(row, Path(config["paths"]["results_dir"]) / cell["name"] / f"seed{seed}.json")
    # A partial run writes its own aggregate without destroying the full comparison.
    aggregate_name = "aggregate.json" if args.cells is None else f"aggregate_{'_'.join(args.cells)}.json"
    save_json_result(aggregate(outputs, selected_cells, seeds), Path(config["paths"]["results_dir"]) / aggregate_name)


if __name__ == "__main__":
    main()

"""Compare character-only and train-context target encoders on held-out words."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import load_word_split
from experiments.exp4_context_encoder.context import build_incoming_contexts
from graph.build import build_graph
from models.corruption_model import ContextCorruptionDetector
from training.config import load_config
from training.corruption import CorruptionGenerator
from training.corruption_eval import evaluate_corruption_detector
from training.corruption_train_loop import train_corruption_detector
from training.negatives import NegativeSampler
from training.splits import induced_subgraph_edges
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result, set_seed

logger = logging.getLogger(__name__)


def _generator(g, train_words, pool, seed: int, stream: int):
    stream_seed = seed + stream * 1_000_000
    edges = induced_subgraph_edges(g, set(train_words))
    return CorruptionGenerator(
        g, NegativeSampler(g, edges, g.edges, seed=stream_seed), seed=stream_seed,
        definition_pool=pool,
    )


def run_cell(g, vocab, config, cell, seed, device):
    set_seed(seed)
    split = load_word_split(g, Path(config["paths"]["splits_dir"]) / f"exp2_seed{seed}.json")
    contexts, context_metadata = build_incoming_contexts(
        g, vocab, split["train"],
        max_definitions=config["context"]["max_definitions"],
        max_tokens=config["context"]["max_tokens"],
    )
    word_strings = {vocab.token_to_idx[word]: word for word in g.words}
    model_cfg = config["model"]
    model = ContextCorruptionDetector(
        vocab, word_strings, contexts, dim=model_cfg["dim"],
        dropout=model_cfg["dropout"], use_context=cell["use_context"],
        matching_head=cell["matching_head"],
    )
    checkpoint = Path(config["paths"]["checkpoints_dir"]) / cell["name"] / f"seed{seed}.pt"
    training = train_corruption_detector(
        model, g, vocab, split["train"], split["val"],
        _generator(g, split["train"], split["train"], seed, 0),
        _generator(g, split["train"], split["val"], seed, 1),
        device, tuple(config["corruption"]["train_levels"]),
        lr=model_cfg["lr"], weight_decay=model_cfg["weight_decay"],
        max_epochs=model_cfg["max_epochs"], patience=model_cfg["patience"],
        checkpoint_path=str(checkpoint), objective="bce",
    )
    load_checkpoint(model, checkpoint, device)
    results = evaluate_corruption_detector(
        model, g, vocab, split["test"],
        _generator(g, split["train"], split["test"], seed, 2),
        tuple(config["corruption"]["eval_levels"]), device,
    )
    return {
        **run_metadata(seed, config), "cell": cell,
        "protocol": "held-out target words; contexts built from train definitions only",
        "context_metadata": context_metadata,
        "training": training, "results": results, "param_count": model.n_parameters(),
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
                levels[level][metric] = {
                    "mean": float(np.mean(values)), "std": float(np.std(values)),
                    "per_seed": {str(row["seed"]): value for row, value in zip(rows, values)},
                }
        result["cells"][cell["name"]] = {
            "use_context": cell["use_context"], "matching_head": cell["matching_head"],
            "param_count": rows[0]["param_count"],
            "levels": levels,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp4_context_encoder/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config, device = load_config(args.config), get_device()
    seeds = args.seeds or config["seeds"]
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    outputs = []
    for cell in config["cells"]:
        for seed in seeds:
            logger.info("=== context encoder %s seed %d ===", cell["name"], seed)
            row = run_cell(g, vocab, config, cell, seed, device)
            outputs.append(row)
            save_json_result(
                row, Path(config["paths"]["results_dir"]) / cell["name"] / f"seed{seed}.json"
            )
    save_json_result(
        aggregate(outputs, config["cells"], seeds),
        Path(config["paths"]["results_dir"]) / "aggregate.json",
    )


if __name__ == "__main__":
    main()

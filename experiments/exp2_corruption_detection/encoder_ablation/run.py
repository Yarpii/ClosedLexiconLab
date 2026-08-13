"""Run the predeclared 2x2 definition-encoder/training-objective ablation."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import (
    _restricted_train_swaps,
    _scores,
    compute_centroid,
    fit_paired_delta_baseline,
    load_word_split,
    mean_pool,
    reconstruct_test_corruptions,
    scalar_features,
    train_token_frequencies,
)
from graph.build import build_graph
from models.corruption_model import CorruptionDetector
from training.config import load_config
from training.corruption import CorruptionGenerator
from training.corruption_eval import evaluate_corruption_detector
from training.corruption_train_loop import train_corruption_detector
from training.negatives import NegativeSampler
from training.splits import induced_subgraph_edges
from training.utils import (
    get_device, load_checkpoint, run_metadata, save_json_result, set_seed,
)

logger = logging.getLogger(__name__)


def _generator(g, train_words, definition_pool, seed: int, stream: int) -> CorruptionGenerator:
    stream_seed = seed + stream * 1_000_000
    edges = induced_subgraph_edges(g, set(train_words))
    sampler = NegativeSampler(g, edges, g.edges, seed=stream_seed)
    return CorruptionGenerator(
        g, sampler, seed=stream_seed, definition_pool=definition_pool
    )


def _paired_analysis(model, g, vocab, split, seed, device) -> dict:
    train_words, test_words = split["train"], split["test"]
    frequencies = train_token_frequencies(g, train_words)
    train_tokens = [g.entries[g.words[i]].tokens for i in train_words]
    train_vectors = mean_pool(model, vocab, train_tokens, device)
    centroid = compute_centroid(train_vectors)
    train_swaps = _restricted_train_swaps(g, train_words, seed)
    train_borrowed_tokens = [train_swaps[i] for i in train_words]
    train_borrowed_vectors = mean_pool(model, vocab, train_borrowed_tokens, device)

    all_test_corruptions = reconstruct_test_corruptions(g, train_words, test_words, seed)
    test_swaps = all_test_corruptions["definition_swap"]
    test_tokens = [g.entries[g.words[i]].tokens for i in test_words]
    test_borrowed_tokens = [test_swaps[i] for i in test_words]
    test_vectors = mean_pool(model, vocab, test_tokens, device)
    test_borrowed_vectors = mean_pool(model, vocab, test_borrowed_tokens, device)

    def features(tokens, vectors):
        return np.vstack([
            scalar_features(t, v, centroid, frequencies)
            for t, v in zip(tokens, vectors)
        ])

    return fit_paired_delta_baseline(
        features(train_tokens, train_vectors),
        features(train_borrowed_tokens, train_borrowed_vectors),
        _scores(model, vocab, train_words, train_tokens, g, device),
        _scores(model, vocab, train_words, train_borrowed_tokens, g, device),
        features(test_tokens, test_vectors),
        features(test_borrowed_tokens, test_borrowed_vectors),
        _scores(model, vocab, test_words, test_tokens, g, device),
        _scores(model, vocab, test_words, test_borrowed_tokens, g, device),
        seed,
    )


def _reuse_control(config: dict, cell: dict, seed: int) -> dict:
    paths = config["paths"]
    base = json.loads(
        (Path(paths["base_results_dir"]) / f"exp2_seed{seed}.json").read_text(encoding="utf-8")
    )
    diagnostic = json.loads(
        (Path(paths["diagnostics_dir"]) / f"definition_swap_seed{seed}.json").read_text(encoding="utf-8")
    )
    return {
        **run_metadata(seed, config), "cell": cell, "reused_existing_control": True,
        "results": base["results"], "training": base["training"],
        "param_count": base["param_count"],
        "paired_delta_baseline": diagnostic["paired_delta_baseline"],
    }


def _run_new_cell(g, vocab, config: dict, cell: dict, seed: int, device) -> dict:
    set_seed(seed)
    paths, model_cfg = config["paths"], config["model"]
    split = load_word_split(g, Path(paths["splits_dir"]) / f"exp2_seed{seed}.json")
    model = CorruptionDetector(
        vocab, dim=model_cfg["dim"], dropout=model_cfg["dropout"],
        encoder_type=cell["encoder"],
    )
    checkpoint = Path(paths["checkpoints_dir"]) / cell["name"] / f"seed{seed}.pt"
    training = train_corruption_detector(
        model, g, vocab, split["train"], split["val"],
        _generator(g, split["train"], split["train"], seed, 0),
        _generator(g, split["train"], split["val"], seed, 1), device,
        tuple(config["corruption"]["train_levels"]),
        lr=model_cfg["lr"], weight_decay=model_cfg["weight_decay"],
        max_epochs=model_cfg["max_epochs"], patience=model_cfg["patience"],
        checkpoint_path=str(checkpoint), objective=cell["objective"],
    )
    load_checkpoint(model, checkpoint, device)
    model.eval()
    results = evaluate_corruption_detector(
        model, g, vocab, split["test"],
        _generator(g, split["train"], split["test"], seed, 2),
        tuple(config["corruption"]["eval_levels"]), device,
    )
    return {
        **run_metadata(seed, config), "cell": cell, "reused_existing_control": False,
        "results": results, "training": training,
        "param_count": model.n_parameters(),
        "paired_delta_baseline": _paired_analysis(model, g, vocab, split, seed, device),
    }


def _aggregate(outputs: list[dict], cells: list[dict], seeds: list[int]) -> dict:
    aggregate = {"seeds": seeds, "cells": {}}
    for cell in cells:
        rows = [o for o in outputs if o["cell"]["name"] == cell["name"]]
        levels = rows[0]["results"].keys()
        level_summary = {}
        for level in levels:
            level_summary[level] = {}
            for metric in ("roc_auc", "pr_auc"):
                values = [r["results"][level]["classification"][metric] for r in rows]
                level_summary[level][metric] = {
                    "mean": float(np.mean(values)), "std": float(np.std(values)),
                    "per_seed": {str(r["seed"]): v for r, v in zip(rows, values)},
                }
        paired = [r["paired_delta_baseline"]["against_detector_preference"]["roc_auc"] for r in rows]
        aggregate["cells"][cell["name"]] = {
            "encoder": cell["encoder"], "objective": cell["objective"],
            "param_count": rows[0]["param_count"], "levels": level_summary,
            "paired_delta_detector_preference_auc": {
                "mean": float(np.mean(paired)), "std": float(np.std(paired)),
                "per_seed": {str(r["seed"]): v for r, v in zip(rows, paired)},
            },
        }
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp2_corruption_detection/encoder_ablation/config.yaml")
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
            logger.info("=== cell %s seed %d ===", cell["name"], seed)
            out = (_reuse_control(config, cell, seed) if cell.get("reuse_control")
                   else _run_new_cell(g, vocab, config, cell, seed, device))
            outputs.append(out)
            save_json_result(
                out, Path(config["paths"]["results_dir"]) / cell["name"] / f"seed{seed}.json"
            )
    save_json_result(
        _aggregate(outputs, config["cells"], seeds),
        Path(config["paths"]["results_dir"]) / "aggregate.json",
    )


if __name__ == "__main__":
    main()

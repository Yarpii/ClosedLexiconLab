"""Run a known-word ceiling and diagnose inductive performance by word exposure."""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from data.adapter import load_default_lexicon
from data.text_vocab import TextVocab, build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import (
    _scores,
    load_word_split,
    reconstruct_test_corruptions,
)
from graph.build import LexiconGraph, build_graph
from models.corruption_model import CorruptionDetector
from training.config import load_config
from training.corruption import CorruptionGenerator
from training.corruption_eval import evaluate_corruption_detector
from training.corruption_train_loop import train_corruption_detector
from training.metrics import binary_classification_metrics
from training.negatives import NegativeSampler
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result, set_seed

logger = logging.getLogger(__name__)

EXPOSURE_BUCKETS = ("0", "1", "2-5", "6+")


def exposure_bucket(count: int) -> str:
    if count < 0:
        raise ValueError("exposure count cannot be negative")
    if count == 0:
        return "0"
    if count == 1:
        return "1"
    if count <= 5:
        return "2-5"
    return "6+"


def _generator(g: LexiconGraph, pool: tuple[int, ...], seed: int, stream: int) -> CorruptionGenerator:
    stream_seed = seed + stream * 1_000_000
    sampler = NegativeSampler(g, g.edges, g.edges, seed=stream_seed)
    return CorruptionGenerator(g, sampler, seed=stream_seed, definition_pool=pool)


def evaluate_inductive_exposure(
    model: CorruptionDetector,
    g: LexiconGraph,
    vocab: TextVocab,
    split: dict[str, tuple[int, ...]],
    seed: int,
    device: torch.device,
) -> dict:
    """Score corrected Experiment-2 definition swaps by target-token exposure."""
    train_frequency = Counter(
        token
        for idx in split["train"]
        for token in g.entries[g.words[idx]].tokens
    )
    test_words = split["test"]
    corruptions = reconstruct_test_corruptions(g, split["train"], test_words, seed)
    own_tokens = [g.entries[g.words[idx]].tokens for idx in test_words]
    borrowed_tokens = [corruptions["definition_swap"][idx] for idx in test_words]
    own_scores = _scores(model, vocab, test_words, own_tokens, g, device)
    borrowed_scores = _scores(model, vocab, test_words, borrowed_tokens, g, device)

    buckets: dict[str, dict] = {}
    counts = np.asarray([train_frequency[g.words[idx]] for idx in test_words])
    for name in EXPOSURE_BUCKETS:
        positions = [i for i, count in enumerate(counts) if exposure_bucket(int(count)) == name]
        positive = own_scores[positions]
        negative = borrowed_scores[positions]
        labels = [1] * len(positions) + [0] * len(positions)
        metrics = binary_classification_metrics(
            np.concatenate([positive, negative]), labels
        ).to_dict()
        buckets[name] = {
            "n_words": len(positions),
            "classification": metrics,
            "pairwise_accuracy": float(np.mean(positive > negative)),
            "mean_train_token_exposure": float(np.mean(counts[positions])),
        }
    return {
        "definition_swap_by_target_exposure": buckets,
        "exposure_definition": "number of occurrences of the held-out target word in train definitions",
    }


def run_seed(
    g: LexiconGraph, vocab: TextVocab, config: dict, seed: int, device: torch.device
) -> dict:
    set_seed(seed)
    paths, model_cfg = config["paths"], config["model"]
    all_words = tuple(range(g.n_nodes))

    # This is deliberately transductive: all positive dictionary entries are known.
    # Independent streams test generalization to newly sampled corruptions, not to
    # unseen target words.
    model = CorruptionDetector(vocab, dim=model_cfg["dim"], dropout=model_cfg["dropout"])
    checkpoint = Path(paths["checkpoints_dir"]) / f"known_word_seed{seed}.pt"
    training = train_corruption_detector(
        model, g, vocab, all_words, all_words,
        _generator(g, all_words, seed, 10),
        _generator(g, all_words, seed, 11),
        device, tuple(config["corruption"]["train_levels"]),
        lr=model_cfg["lr"], weight_decay=model_cfg["weight_decay"],
        max_epochs=model_cfg["max_epochs"], patience=model_cfg["patience"],
        checkpoint_path=str(checkpoint), objective="bce",
    )
    load_checkpoint(model, checkpoint, device)
    known_word_results = evaluate_corruption_detector(
        model, g, vocab, all_words, _generator(g, all_words, seed, 12),
        tuple(config["corruption"]["eval_levels"]), device,
    )

    split = load_word_split(
        g, Path(paths["exp2_splits_dir"]) / f"exp2_seed{seed}.json"
    )
    inductive_model = CorruptionDetector(
        vocab, dim=model_cfg["dim"], dropout=model_cfg["dropout"]
    ).to(device)
    load_checkpoint(
        inductive_model,
        Path(paths["exp2_checkpoints_dir"]) / f"corruption_seed{seed}.pt",
        device,
    )
    inductive_model.eval()
    exposure = evaluate_inductive_exposure(
        inductive_model, g, vocab, split, seed, device
    )
    return {
        **run_metadata(seed, config),
        "protocol": {
            "known_word_scope": "transductive ceiling; all positive entries known during training",
            "validation_and_test": "independent corruption RNG streams",
            "inductive_comparison": "corrected Experiment-2 checkpoint; held-out target words",
        },
        "known_word_results": known_word_results,
        "known_word_training": training,
        "known_word_param_count": model.n_parameters(),
        "inductive_exposure": exposure,
    }


def aggregate(outputs: list[dict]) -> dict:
    summary: dict = {"seeds": [row["seed"] for row in outputs], "known_word_levels": {}, "inductive_exposure": {}}
    levels = outputs[0]["known_word_results"]
    for level in levels:
        summary["known_word_levels"][level] = {}
        for metric in ("roc_auc", "pr_auc"):
            values = [row["known_word_results"][level]["classification"][metric] for row in outputs]
            summary["known_word_levels"][level][metric] = {
                "mean": float(np.mean(values)), "std": float(np.std(values)),
                "per_seed": {str(row["seed"]): value for row, value in zip(outputs, values)},
            }
    for bucket in EXPOSURE_BUCKETS:
        rows = [row["inductive_exposure"]["definition_swap_by_target_exposure"][bucket] for row in outputs]
        summary["inductive_exposure"][bucket] = {
            "mean_n_words": float(np.mean([row["n_words"] for row in rows])),
            "roc_auc": {
                "mean": float(np.mean([row["classification"]["roc_auc"] for row in rows])),
                "std": float(np.std([row["classification"]["roc_auc"] for row in rows])),
            },
            "pairwise_accuracy": {
                "mean": float(np.mean([row["pairwise_accuracy"] for row in rows])),
                "std": float(np.std([row["pairwise_accuracy"] for row in rows])),
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp3_known_word_consistency/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config, device = load_config(args.config), get_device()
    seeds = args.seeds or config["seeds"]
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    outputs = []
    for seed in seeds:
        logger.info("=== known-word ceiling seed %d ===", seed)
        output = run_seed(g, vocab, config, seed, device)
        outputs.append(output)
        save_json_result(
            output, Path(config["paths"]["results_dir"]) / f"exp3_seed{seed}.json"
        )
    save_json_result(
        aggregate(outputs), Path(config["paths"]["results_dir"]) / "aggregate.json"
    )


if __name__ == "__main__":
    main()

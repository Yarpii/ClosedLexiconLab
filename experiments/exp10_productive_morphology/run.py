"""Evaluate nonce affixes and exact permutation invariance of Exp. 9 models."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp10_productive_morphology.audit import audit_model
from graph.build import build_graph
from models.corruption_model import EvidenceAttentionCorruptionDetector
from training.config import load_config
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result


def aggregate(rows: list[dict], seeds: list[int]) -> dict:
    metrics = {}
    for variant in ("canonical", "moved", "shuffled"):
        metrics[variant] = {}
        for metric in ("accuracy", "mrr", "mean_correct_score"):
            values = [row["audit"]["variants"][variant][metric] for row in rows]
            metrics[variant][metric] = {
                "mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values,
            }
    invariance = {}
    for metric in rows[0]["audit"]["invariance"]:
        values = [row["audit"]["invariance"][metric] for row in rows]
        invariance[metric] = {"max": float(max(values)), "per_seed": values}
    return {
        "seeds": seeds,
        "task": {
            "n_stems": rows[0]["audit"]["n_stems"],
            "n_affixes": rows[0]["audit"]["n_affixes"],
            "n_cases": rows[0]["audit"]["n_cases"],
            "chance_accuracy": rows[0]["audit"]["chance_accuracy"],
        },
        "metrics": metrics,
        "invariance": invariance,
        "interpretation": "Mean pooling is exactly invariant to character order; nonce scores can diagnose character-bag associations but cannot establish productive affix rules.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp10_productive_morphology/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    seeds = args.seeds or config["seeds"]
    device = get_device()
    graph = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(graph.entries.values()))
    word_strings = {vocab.token_to_idx[word]: word for word in graph.words}
    rows = []
    for seed in seeds:
        model = EvidenceAttentionCorruptionDetector(
            vocab, word_strings, {}, dim=32, dropout=0.3, use_evidence=False,
        ).to(device)
        checkpoint = Path(config["paths"]["checkpoints_dir"]) / f"seed{seed}.pt"
        load_checkpoint(model, checkpoint, device)
        audit = audit_model(model, vocab, config["nonce_stems"], device, seed)
        row = {**run_metadata(seed, config), "source_checkpoint": str(checkpoint), "audit": audit}
        rows.append(row)
        save_json_result(row, Path(config["paths"]["results_dir"]) / f"seed{seed}.json")
    save_json_result(aggregate(rows, seeds), Path(config["paths"]["results_dir"]) / "aggregate.json")


if __name__ == "__main__":
    main()

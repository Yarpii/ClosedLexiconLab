"""Measure whether more train definitions create better inductive retrieval."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import load_word_split
from experiments.exp5_graph_retrieval.run import (
    _generator, evaluate_retrieval, train_infonce, visible_reference_edges,
)
from graph.build import build_graph
from models.corruption_model import GraphContextCorruptionDetector
from training.config import load_config
from training.corruption_eval import evaluate_corruption_detector
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result, set_seed

logger = logging.getLogger(__name__)


def nested_train_subset(train_words: tuple[int, ...], fraction: float) -> tuple[int, ...]:
    if not 0 < fraction <= 1:
        raise ValueError("training fraction must be in (0, 1]")
    count = max(2, int(len(train_words) * fraction))
    return train_words[:count]


def context_coverage(visible_edges, targets):
    incoming = {idx: 0 for idx in targets}
    for _, dst in visible_edges:
        if dst in incoming:
            incoming[dst] += 1
    values = np.asarray(list(incoming.values()), dtype=float)
    return {
        "n_targets": len(targets), "n_zero_context": int(np.sum(values == 0)),
        "zero_context_fraction": float(np.mean(values == 0)),
        "mean_incoming_references": float(np.mean(values)),
        "median_incoming_references": float(np.median(values)),
        "max_incoming_references": int(np.max(values)),
    }


def make_model(g, vocab, visible, cfg):
    return GraphContextCorruptionDetector(
        vocab, {vocab.token_to_idx[word]: word for word in g.words},
        [vocab.token_to_idx[word] for word in g.words], visible,
        dim=cfg["dim"], dropout=cfg["dropout"], n_layers=cfg["n_layers"],
        matching_head="cosine",
    )


def run_point(g, vocab, config, split, seed, fraction, device):
    # Reset initialization/dropout independently at every declared curve point.
    set_seed(seed + int(fraction * 10_000))
    subset = nested_train_subset(split["train"], fraction)
    visible = visible_reference_edges(g, subset)
    cfg = config["model"]
    model = make_model(g, vocab, visible, cfg)
    tag = f"f{int(fraction * 100):03d}"
    checkpoint = Path(config["paths"]["checkpoints_dir"]) / tag / f"seed{seed}.pt"
    training = train_infonce(
        model, g, vocab, subset, split["val"], device, cfg, checkpoint
    )
    load_checkpoint(model, checkpoint, device)
    definition = evaluate_corruption_detector(
        model, g, vocab, split["test"],
        _generator(g, subset, split["test"], seed, 2),
        ("definition_swap",), device,
    )["definition_swap"]["classification"]
    retrieval_50 = evaluate_retrieval(model, g, vocab, split["test"], device, seed, 49)
    retrieval_full = evaluate_retrieval(
        model, g, vocab, split["test"], device, seed, len(split["test"]) - 1
    )
    return {
        **run_metadata(seed, config), "fraction": fraction,
        "n_train_definitions": len(subset), "n_visible_reference_edges": len(visible),
        "coverage": context_coverage(visible, split["test"]),
        "training": training, "definition_swap": definition,
        "retrieval_50": retrieval_50, "retrieval_full": retrieval_full,
    }


def aggregate(rows, fractions, seeds):
    result = {"seeds": seeds, "fractions": fractions, "curve": {}}
    for fraction in fractions:
        selected = [row for row in rows if row["fraction"] == fraction]
        tag = f"{int(fraction * 100)}%"
        point = {
            "mean_train_definitions": float(np.mean([r["n_train_definitions"] for r in selected])),
            "mean_visible_reference_edges": float(np.mean([r["n_visible_reference_edges"] for r in selected])),
        }
        for key in ("zero_context_fraction", "mean_incoming_references"):
            values = [r["coverage"][key] for r in selected]
            point[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        metrics = {
            "definition_roc_auc": [r["definition_swap"]["roc_auc"] for r in selected],
            "retrieval_50_mrr": [r["retrieval_50"]["mrr"] for r in selected],
            "retrieval_full_mrr": [r["retrieval_full"]["mrr"] for r in selected],
            "retrieval_full_hits_at_1": [r["retrieval_full"]["hits_at_1"] for r in selected],
        }
        for name, values in metrics.items():
            point[name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
        result["curve"][tag] = point

    density = np.asarray([row["coverage"]["mean_incoming_references"] for row in rows])
    result["across_all_12_runs_spearman"] = {}
    for name, values in {
        "definition_roc_auc": [row["definition_swap"]["roc_auc"] for row in rows],
        "retrieval_50_mrr": [row["retrieval_50"]["mrr"] for row in rows],
        "retrieval_full_mrr": [row["retrieval_full"]["mrr"] for row in rows],
    }.items():
        statistic = spearmanr(density, values)
        result["across_all_12_runs_spearman"][name] = {
            "rho": float(statistic.statistic), "p_value": float(statistic.pvalue),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp7_density_curve/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config); seeds = args.seeds or config["seeds"]
    device = get_device(); g = build_graph(load_default_lexicon()); vocab = build_text_vocab(list(g.entries.values()))
    rows = []
    for seed in seeds:
        split = load_word_split(g, Path(config["paths"]["splits_dir"]) / f"exp2_seed{seed}.json")
        for fraction in config["fractions"]:
            logger.info("=== density %.0f%% seed %d ===", fraction * 100, seed)
            row = run_point(g, vocab, config, split, seed, fraction, device); rows.append(row)
            save_json_result(row, Path(config["paths"]["results_dir"]) / f"f{int(fraction*100):03d}" / f"seed{seed}.json")
    save_json_result(aggregate(rows, config["fractions"], seeds), Path(config["paths"]["results_dir"]) / "aggregate.json")


if __name__ == "__main__": main()

"""Entrypoint for Experiment 2: definition consistency / corruption detection.

Usage: python -m experiments.exp2_corruption_detection.run [--config path] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from graph.build import build_graph
from models.corruption_model import CorruptionDetector
from training.config import load_config
from training.corruption import CorruptionGenerator
from training.corruption_eval import evaluate_corruption_detector
from training.corruption_train_loop import train_corruption_detector
from training.negatives import NegativeSampler
from training.splits import induced_subgraph_edges, split_words
from training.utils import (
    SeedResult,
    aggregate_seed_results,
    get_device,
    load_checkpoint,
    run_metadata,
    save_json_result,
    set_seed,
)

logger = logging.getLogger(__name__)


def _save_word_split(g, split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": split.seed,
        "train": [g.words[w] for w in split.train_words],
        "val": [g.words[w] for w in split.val_words],
        "test": [g.words[w] for w in split.test_words],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_one_seed(g, vocab, config: dict, seed: int, device: torch.device) -> dict:
    set_seed(seed)
    split_cfg = config["split"]
    split = split_words(g, seed=seed, train_frac=split_cfg["train_frac"], val_frac=split_cfg["val_frac"])
    _save_word_split(g, split, Path(config["paths"]["splits_dir"]) / f"exp2_seed{seed}.json")

    # Train-only induced subgraph: hard/degree-aware corruption candidates for a
    # val/test word are never informed by that word's (or other held-out words')
    # graph connectivity -- only by connectivity among train words.
    train_graph_edges = induced_subgraph_edges(g, set(split.train_words))
    def corruption_generator(stream: int, definition_pool: tuple[int, ...]) -> CorruptionGenerator:
        stream_seed = seed + stream * 1_000_000
        sampler = NegativeSampler(g, train_graph_edges, g.edges, seed=stream_seed)
        return CorruptionGenerator(
            g, sampler, seed=stream_seed, definition_pool=definition_pool
        )

    train_generator = corruption_generator(0, split.train_words)
    val_generator = corruption_generator(1, split.val_words)

    corr_cfg = config["corruption"]
    model_cfg = config["model"]
    model = CorruptionDetector(vocab, dim=model_cfg["dim"], dropout=model_cfg["dropout"])
    ckpt_path = Path(config["paths"]["checkpoints_dir"]) / f"corruption_seed{seed}.pt"

    train_info = train_corruption_detector(
        model, g, vocab, split.train_words, split.val_words,
        train_generator, val_generator, device,
        tuple(corr_cfg["train_levels"]),
        lr=model_cfg["lr"], weight_decay=model_cfg["weight_decay"],
        max_epochs=model_cfg["max_epochs"], patience=model_cfg["patience"], checkpoint_path=str(ckpt_path),
    )
    load_checkpoint(model, ckpt_path, device)

    test_results = evaluate_corruption_detector(
        model, g, vocab, split.test_words, corruption_generator(2, split.test_words),
        tuple(corr_cfg["eval_levels"]), device
    )

    return {
        "seed": seed,
        "results": test_results,
        "training": train_info,
        "param_count": model.n_parameters(),
        "n_test_words": len(split.test_words),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp2_corruption_detection/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    seeds = args.seeds or config["seeds"]
    device = get_device()
    logger.info("using device: %s", device)

    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    logger.info("graph: %d nodes, %d edges; text vocab size %d", g.n_nodes, g.n_edges, vocab.size)

    per_seed_outputs = []
    for seed in seeds:
        logger.info("=== seed %d ===", seed)
        out = run_one_seed(g, vocab, config, seed, device)
        per_seed_outputs.append(out)
        meta = run_metadata(seed, config)
        save_json_result({**meta, **out}, Path(config["paths"]["results_dir"]) / f"exp2_seed{seed}.json")

    level_names = [lv for lv in per_seed_outputs[0]["results"].keys()]
    aggregate: dict[str, dict] = {}
    for level in level_names:
        seed_results = []
        for out in per_seed_outputs:
            metrics = dict(out["results"][level]["classification"])
            seed_results.append(SeedResult(seed=out["seed"], metrics=metrics))
        aggregate[level] = aggregate_seed_results(seed_results)

    save_json_result(
        {"seeds": seeds, "aggregate": aggregate, "git_commit": run_metadata(seeds[0], config)["git_commit"]},
        Path(config["paths"]["results_dir"]) / "exp2_aggregate.json",
    )
    logger.info("done. wrote aggregate results to %s", config["paths"]["results_dir"])


if __name__ == "__main__":
    main()

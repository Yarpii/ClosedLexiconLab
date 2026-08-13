"""Train an order-sensitive character CNN on the Experiment 9 family splits."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import _generator, evaluate_retrieval, train_infonce
from experiments.exp9_morphology_audit.families import family_split
from experiments.exp10_productive_morphology.audit import audit_model
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.corruption_eval import evaluate_corruption_detector
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result, set_seed


def aggregate(rows, seeds):
    output = {"seeds": seeds, "metrics": {}, "nonce": {}}
    sources = {
        "definition_roc_auc": lambda r: r["definition_swap"]["roc_auc"],
        "retrieval_50_mrr": lambda r: r["retrieval_50"]["mrr"],
        "retrieval_full_mrr": lambda r: r["retrieval_full"]["mrr"],
        "retrieval_full_hits_at_1": lambda r: r["retrieval_full"]["hits_at_1"],
    }
    for name, getter in sources.items():
        values = [getter(row) for row in rows]
        output["metrics"][name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
    for variant in ("canonical", "moved", "shuffled"):
        output["nonce"][variant] = {}
        for metric in ("accuracy", "mrr"):
            values = [row["nonce_audit"]["variants"][variant][metric] for row in rows]
            output["nonce"][variant][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
    output["order_sensitivity"] = {
        "canonical_minus_moved_accuracy": [row["nonce_audit"]["variants"]["canonical"]["accuracy"] - row["nonce_audit"]["variants"]["moved"]["accuracy"] for row in rows],
        "canonical_minus_shuffled_accuracy": [row["nonce_audit"]["variants"]["canonical"]["accuracy"] - row["nonce_audit"]["variants"]["shuffled"]["accuracy"] for row in rows],
    }
    output["param_count"] = rows[0]["param_count"]
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp11_character_cnn/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    config = load_config(args.config); seeds = args.seeds or config["seeds"]
    device = get_device(); graph = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(graph.entries.values()))
    word_strings = {vocab.token_to_idx[word]: word for word in graph.words}
    rows = []
    for seed in seeds:
        set_seed(seed)
        split, _ = family_split(graph.words, seed, config["split"]["train_frac"], config["split"]["val_frac"])
        model = CharacterCNNCorruptionDetector(vocab, word_strings, dim=config["model"]["dim"], dropout=config["model"]["dropout"])
        checkpoint = Path(config["paths"]["checkpoints_dir"]) / f"seed{seed}.pt"
        training = train_infonce(model, graph, vocab, split["train"], split["val"], device, config["model"], checkpoint)
        load_checkpoint(model, checkpoint, device)
        definition = evaluate_corruption_detector(model, graph, vocab, split["test"], _generator(graph, split["train"], split["test"], seed, 2), ("definition_swap",), device)["definition_swap"]["classification"]
        row = {**run_metadata(seed, config), "training": training, "definition_swap": definition,
            "retrieval_50": evaluate_retrieval(model, graph, vocab, split["test"], device, seed, 49),
            "retrieval_full": evaluate_retrieval(model, graph, vocab, split["test"], device, seed, len(split["test"])-1),
            "nonce_audit": audit_model(model, vocab, config["nonce_stems"], device, seed),
            "param_count": model.n_parameters()}
        rows.append(row); save_json_result(row, Path(config["paths"]["results_dir"]) / f"seed{seed}.json")
    save_json_result(aggregate(rows, seeds), Path(config["paths"]["results_dir"]) / "aggregate.json")


if __name__ == "__main__": main()

"""Train symmetric InfoNCE with same-letter counterfactual spelling candidates."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import _definition_batch, _generator, evaluate_retrieval
from experiments.exp9_morphology_audit.families import family_split
from experiments.exp10_productive_morphology.audit import audit_model, shuffled_characters
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.corruption_eval import evaluate_corruption_detector
from training.utils import EarlyStopping, get_device, load_checkpoint, run_metadata, save_checkpoint, save_json_result, set_seed


def counterfactual_spellings(words: list[str], seed: int) -> tuple[list[str], list[str]]:
    shuffled = [shuffled_characters(word, seed * 1_000_000 + i) for i, word in enumerate(words)]
    reversed_words = [word[::-1] if word[::-1] != word else shuffled[i] for i, word in enumerate(words)]
    return shuffled, reversed_words


def retrieval_mrr(logits: torch.Tensor) -> float:
    labels = torch.arange(logits.shape[0], device=logits.device)
    ranks = (torch.argsort(logits, dim=1, descending=True) == labels[:, None]).nonzero()[:, 1] + 1
    return float((1.0 / ranks.float()).mean())


def train_order_contrast(model, graph, vocab, train_words, val_words, device, cfg, checkpoint, seed):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train_real = [graph.words[i] for i in train_words]
    val_real = [graph.words[i] for i in val_words]
    train_shuffle, train_reverse = counterfactual_spellings(train_real, seed + 120)
    val_shuffle, val_reverse = counterfactual_spellings(val_real, seed + 121)
    train_defs, train_lengths = _definition_batch(graph, vocab, train_words, device)
    val_defs, val_lengths = _definition_batch(graph, vocab, val_words, device)
    train_labels = torch.arange(len(train_words), device=device)
    val_labels = torch.arange(len(val_words), device=device)
    stopper, history = EarlyStopping(patience=cfg["patience"]), []

    for epoch in range(cfg["max_epochs"]):
        model.train(); optimizer.zero_grad()
        real = F.normalize(model.encode_character_strings(train_real, device), dim=-1)
        shuffled = F.normalize(model.encode_character_strings(train_shuffle, device), dim=-1)
        reversed_repr = F.normalize(model.encode_character_strings(train_reverse, device), dim=-1)
        definitions = F.normalize(model.encode_definition(train_defs, train_lengths), dim=-1)
        scale = model.logit_scale.exp().clamp(max=100.0)
        word_to_definition = scale * real @ definitions.T
        definition_to_spelling = scale * definitions @ torch.cat([real, shuffled, reversed_repr]).T
        forward_loss = F.cross_entropy(word_to_definition, train_labels)
        reverse_loss = F.cross_entropy(definition_to_spelling, train_labels)
        loss = 0.5 * (forward_loss + reverse_loss)
        loss.backward(); optimizer.step()

        model.eval()
        with torch.no_grad():
            val_real_repr = F.normalize(model.encode_character_strings(val_real, device), dim=-1)
            val_defs_repr = F.normalize(model.encode_definition(val_defs, val_lengths), dim=-1)
            val_logits = model.logit_scale.exp().clamp(max=100.0) * val_real_repr @ val_defs_repr.T
            val_loss = F.cross_entropy(val_logits, val_labels).item()
            val_mrr = retrieval_mrr(val_logits)
        history.append({"epoch": epoch, "train_loss": float(loss.detach()), "forward_loss": float(forward_loss.detach()),
            "counterfactual_reverse_loss": float(reverse_loss.detach()), "val_loss": val_loss, "val_mrr": val_mrr})
        if stopper.step(val_mrr): save_checkpoint(model, checkpoint)
        if stopper.should_stop: break
    return {"objective": "bidirectional_order_contrastive_infonce", "n_epochs_trained": len(history),
        "best_val_mrr": stopper.best_score, "history": history, "history_tail": history[-5:]}


def evaluate_real_order(model, graph, vocab, test_words, device, seed):
    words = [graph.words[i] for i in test_words]
    shuffled, reversed_words = counterfactual_spellings(words, seed + 122)
    definitions, lengths = _definition_batch(graph, vocab, test_words, device)
    model.eval()
    with torch.no_grad():
        defs = F.normalize(model.encode_definition(definitions, lengths), dim=-1)
        scale = model.logit_scale.exp().clamp(max=100.0)
        scores = {}
        for name, strings in (("canonical", words), ("shuffled", shuffled), ("reversed", reversed_words)):
            reps = F.normalize(model.encode_character_strings(strings, device), dim=-1)
            scores[name] = scale * (defs * reps).sum(dim=-1)
    result = {}
    for control in ("shuffled", "reversed"):
        margins = scores["canonical"] - scores[control]
        result[control] = {"pair_accuracy": float((margins > 0).float().mean()),
            "mean_margin": float(margins.mean()), "median_margin": float(margins.median()),
            "n": len(words)}
    return result


def aggregate(rows, seeds):
    output = {"seeds": seeds, "metrics": {}, "real_order": {}, "baseline_real_order": {}, "nonce": {}, "param_count": rows[0]["param_count"]}
    getters = {
        "definition_roc_auc": lambda r: r["definition_swap"]["roc_auc"],
        "retrieval_50_mrr": lambda r: r["retrieval_50"]["mrr"],
        "retrieval_full_mrr": lambda r: r["retrieval_full"]["mrr"],
        "retrieval_full_hits_at_1": lambda r: r["retrieval_full"]["hits_at_1"],
    }
    for name, getter in getters.items():
        values = [getter(row) for row in rows]
        output["metrics"][name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
    for control in ("shuffled", "reversed"):
        output["real_order"][control] = {}
        output["baseline_real_order"][control] = {}
        for metric in ("pair_accuracy", "mean_margin"):
            values = [row["real_order"][control][metric] for row in rows]
            output["real_order"][control][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
            baseline_values = [row["baseline_real_order"][control][metric] for row in rows]
            output["baseline_real_order"][control][metric] = {"mean": float(np.mean(baseline_values)), "std": float(np.std(baseline_values)), "per_seed": baseline_values}
    for variant in ("canonical", "moved", "shuffled"):
        output["nonce"][variant] = {}
        for metric in ("accuracy", "mrr"):
            values = [row["nonce_audit"]["variants"][variant][metric] for row in rows]
            output["nonce"][variant][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
    return output


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="experiments/exp12_order_contrast/config.yaml"); parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args(); config = load_config(args.config); seeds = args.seeds or config["seeds"]
    device = get_device(); graph = build_graph(load_default_lexicon()); vocab = build_text_vocab(list(graph.entries.values()))
    word_strings = {vocab.token_to_idx[word]: word for word in graph.words}; rows = []
    for seed in seeds:
        set_seed(seed); split, _ = family_split(graph.words, seed, config["split"]["train_frac"], config["split"]["val_frac"])
        model = CharacterCNNCorruptionDetector(vocab, word_strings, dim=config["model"]["dim"], dropout=config["model"]["dropout"])
        checkpoint = Path(config["paths"]["checkpoints_dir"]) / f"seed{seed}.pt"
        training = train_order_contrast(model, graph, vocab, split["train"], split["val"], device, config["model"], checkpoint, seed)
        load_checkpoint(model, checkpoint, device)
        baseline = CharacterCNNCorruptionDetector(vocab, word_strings, dim=config["model"]["dim"], dropout=config["model"]["dropout"]).to(device)
        load_checkpoint(baseline, Path(config["paths"]["baseline_checkpoints_dir"]) / f"seed{seed}.pt", device)
        definition = evaluate_corruption_detector(model, graph, vocab, split["test"], _generator(graph, split["train"], split["test"], seed, 2), ("definition_swap",), device)["definition_swap"]["classification"]
        row = {**run_metadata(seed, config), "training": training, "definition_swap": definition,
            "retrieval_50": evaluate_retrieval(model, graph, vocab, split["test"], device, seed, 49),
            "retrieval_full": evaluate_retrieval(model, graph, vocab, split["test"], device, seed, len(split["test"])-1),
            "real_order": evaluate_real_order(model, graph, vocab, split["test"], device, seed),
            "baseline_real_order": evaluate_real_order(baseline, graph, vocab, split["test"], device, seed),
            "nonce_audit": audit_model(model, vocab, config["nonce_stems"], device, seed), "param_count": model.n_parameters()}
        rows.append(row); save_json_result(row, Path(config["paths"]["results_dir"]) / f"seed{seed}.json")
    save_json_result(aggregate(rows, seeds), Path(config["paths"]["results_dir"]) / "aggregate.json")


if __name__ == "__main__": main()

"""Test whether spelling deltas retrieve train-derived semantic affix prototypes."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import _definition_batch
from experiments.exp9_morphology_audit.families import family_split
from experiments.exp10_productive_morphology.audit import shuffled_characters
from experiments.exp13_semantic_affix.pairs import AFFIX_RULES, lexicon_affix_pairs, move_affix_on_real_base
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result


def pair_partitions(pairs, split):
    membership = {idx: part for part, members in split.items() for idx in members}
    output = {part: {} for part in split}
    excluded = {}
    for affix, values in pairs.items():
        for base, derived in values:
            if membership[base] != membership[derived]:
                excluded[affix] = excluded.get(affix, 0) + 1
                continue
            output[membership[base]].setdefault(affix, []).append((base, derived))
    return output, excluded


def encode_definitions(model, graph, vocab, indices, device):
    padded, lengths = _definition_batch(graph, vocab, indices, device)
    return model.encode_definition(padded, lengths)


def classification(scores: torch.Tensor, labels: torch.Tensor) -> dict:
    predictions = scores.argmax(dim=1)
    ranks = (torch.argsort(scores, dim=1, descending=True) == labels[:, None]).nonzero()[:, 1] + 1
    return {"accuracy": float((predictions == labels).float().mean()),
        "mrr": float((1.0 / ranks.float()).mean()), "n": int(len(labels))}


def evaluate_model(model, graph, vocab, split, config, device, seed):
    partitioned, excluded = pair_partitions(lexicon_affix_pairs(graph.words), split)
    eligible = [name for name in AFFIX_RULES
        if len(partitioned["train"].get(name, [])) >= config["evaluation"]["min_train_pairs"]
        and len(partitioned["test"].get(name, [])) >= config["evaluation"]["min_test_pairs"]]
    if len(eligible) < 2:
        raise ValueError("fewer than two affixes satisfy pair-count thresholds")
    model.eval()
    with torch.no_grad():
        prototypes = []
        for affix in eligible:
            pairs = partitioned["train"][affix]
            bases = encode_definitions(model, graph, vocab, [p[0] for p in pairs], device)
            derived = encode_definitions(model, graph, vocab, [p[1] for p in pairs], device)
            prototypes.append(F.normalize((derived - bases).mean(dim=0), dim=0))
        prototypes = torch.stack(prototypes)

        labels, def_deltas, word_deltas, moved_deltas, shuffled_deltas = [], [], [], [], []
        examples = []
        for label, affix_name in enumerate(eligible):
            affix, position = AFFIX_RULES[affix_name]
            for pair_index, (base_idx, derived_idx) in enumerate(partitioned["test"][affix_name]):
                base, derived = graph.words[base_idx], graph.words[derived_idx]
                base_def = encode_definitions(model, graph, vocab, [base_idx], device)[0]
                derived_def = encode_definitions(model, graph, vocab, [derived_idx], device)[0]
                base_word = model.encode_character_strings([base], device)[0]
                real_word = model.encode_character_strings([derived], device)[0]
                moved = move_affix_on_real_base(base, affix, position)
                shuffled = shuffled_characters(derived, seed * 1_000_000 + label * 10_000 + pair_index)
                moved_word = model.encode_character_strings([moved], device)[0]
                shuffled_word = model.encode_character_strings([shuffled], device)[0]
                labels.append(label); def_deltas.append(derived_def-base_def); word_deltas.append(real_word-base_word)
                moved_deltas.append(moved_word-base_word); shuffled_deltas.append(shuffled_word-base_word)
                examples.append({"affix": affix_name, "base": base, "derived": derived, "moved": moved, "shuffled": shuffled})
        labels_t = torch.tensor(labels, device=device)
        def score(deltas): return F.normalize(torch.stack(deltas), dim=-1) @ prototypes.T
        scored = {"definition_delta_oracle": score(def_deltas),
            "canonical_spelling_delta": score(word_deltas),
            "moved_spelling_delta": score(moved_deltas),
            "shuffled_spelling_delta": score(shuffled_deltas)}
        metrics = {name: classification(values, labels_t) for name, values in scored.items()}
        # A cyclic relabel preserves every prototype and score distribution but
        # deliberately assigns each affix the wrong semantic prototype.
        metrics["wrong_label_prototype"] = classification(
            scored["canonical_spelling_delta"].roll(1, dims=1), labels_t
        )
        correct = scored["canonical_spelling_delta"].gather(1, labels_t[:, None]).squeeze(1)
        preferences = {}
        for control in ("moved_spelling_delta", "shuffled_spelling_delta"):
            control_correct = scored[control].gather(1, labels_t[:, None]).squeeze(1)
            margin = correct - control_correct
            preferences[control] = {"canonical_preference": float((margin > 0).float().mean()),
                "mean_correct_prototype_margin": float(margin.mean())}
    return {"eligible_affixes": eligible, "chance_accuracy": 1/len(eligible),
        "excluded_cross_split_pairs": excluded,
        "pair_counts": {part: {a: len(partitioned[part].get(a, [])) for a in eligible} for part in ("train","val","test")},
        "metrics": metrics, "paired_preferences": preferences, "examples": examples[:15]}


def aggregate(rows, seeds, model_names):
    output = {"seeds": seeds, "models": {}}
    for model_name in model_names:
        selected = [row["models"][model_name] for row in rows]
        metrics = {}
        for metric_name in selected[0]["metrics"]:
            metrics[metric_name] = {}
            for value_name in ("accuracy", "mrr"):
                values = [result["metrics"][metric_name][value_name] for result in selected]
                metrics[metric_name][value_name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
        output["models"][model_name] = {"metrics": metrics,
            "eligible_affixes_per_seed": [result["eligible_affixes"] for result in selected],
            "test_pairs_per_seed": [sum(result["pair_counts"]["test"].values()) for result in selected],
            "chance_accuracy_per_seed": [result["chance_accuracy"] for result in selected]}
        output["models"][model_name]["paired_preferences"] = {}
        for control in ("moved_spelling_delta", "shuffled_spelling_delta"):
            output["models"][model_name]["paired_preferences"][control] = {}
            for value_name in ("canonical_preference", "mean_correct_prototype_margin"):
                values = [result["paired_preferences"][control][value_name] for result in selected]
                output["models"][model_name]["paired_preferences"][control][value_name] = {
                    "mean": float(np.mean(values)), "std": float(np.std(values)), "per_seed": values}
    return output


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp13_semantic_affix/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None)
    args=parser.parse_args(); config=load_config(args.config); seeds=args.seeds or config["seeds"]
    device=get_device(); graph=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(graph.entries.values()))
    strings={vocab.token_to_idx[word]:word for word in graph.words}; rows=[]
    checkpoints={"cnn_infonce":config["paths"]["exp11_checkpoints_dir"],"order_contrast":config["paths"]["exp12_checkpoints_dir"]}
    for seed in seeds:
        split,_=family_split(graph.words,seed,config["split"]["train_frac"],config["split"]["val_frac"]); models={}
        for name,directory in checkpoints.items():
            model=CharacterCNNCorruptionDetector(vocab,strings,dim=32,dropout=.3).to(device); load_checkpoint(model,Path(directory)/f"seed{seed}.pt",device)
            models[name]=evaluate_model(model,graph,vocab,split,config,device,seed)
        row={**run_metadata(seed,config),"models":models}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    save_json_result(aggregate(rows,seeds,list(checkpoints)),Path(config["paths"]["results_dir"])/"aggregate.json")


if __name__=="__main__": main()

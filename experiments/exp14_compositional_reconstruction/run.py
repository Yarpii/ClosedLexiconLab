"""Predict a hidden derived definition from base definition + train-only affix delta."""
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
from experiments.exp13_semantic_affix.pairs import AFFIX_RULES, lexicon_affix_pairs
from experiments.exp13_semantic_affix.run import encode_definitions, pair_partitions
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result


def ranking_metrics(scores: torch.Tensor, targets: torch.Tensor) -> dict:
    order = torch.argsort(scores, dim=1, descending=True)
    ranks = (order == targets[:, None]).nonzero()[:, 1].float() + 1
    return {"mrr": float((1 / ranks).mean()), "hits_at_1": float((ranks <= 1).float().mean()),
        "hits_at_5": float((ranks <= 5).float().mean()), "median_rank": float(ranks.median()),
        "mean_rank": float(ranks.mean()), "n": int(len(ranks)), "ranks": ranks.cpu().tolist()}


def evaluate_model(model, graph, vocab, split, config, device):
    partitioned, excluded = pair_partitions(lexicon_affix_pairs(graph.words), split)
    eligible = [name for name in AFFIX_RULES
        if len(partitioned["train"].get(name, [])) >= config["evaluation"]["min_train_pairs"]
        and len(partitioned["test"].get(name, [])) >= config["evaluation"]["min_test_pairs"]]
    if len(eligible) < 2: raise ValueError("fewer than two eligible affixes")
    model.eval()
    with torch.no_grad():
        deltas = []
        for affix in eligible:
            pairs = partitioned["train"][affix]
            base = encode_definitions(model, graph, vocab, [p[0] for p in pairs], device)
            derived = encode_definitions(model, graph, vocab, [p[1] for p in pairs], device)
            deltas.append((derived-base).mean(dim=0))
        deltas = torch.stack(deltas)
        test_indices = list(split["test"])
        candidate_defs = F.normalize(encode_definitions(model, graph, vocab, test_indices, device), dim=-1)
        candidate_position = {word_idx: position for position, word_idx in enumerate(test_indices)}
        bases=[]; targets=[]; labels=[]; derived_strings=[]; examples=[]
        for label, affix in enumerate(eligible):
            for base_idx, derived_idx in partitioned["test"][affix]:
                bases.append(base_idx); targets.append(candidate_position[derived_idx]); labels.append(label)
                derived_strings.append(graph.words[derived_idx])
                examples.append({"affix":affix,"base":graph.words[base_idx],"derived":graph.words[derived_idx]})
        base_repr=encode_definitions(model,graph,vocab,bases,device)
        labels_t=torch.tensor(labels,device=device); targets_t=torch.tensor(targets,device=device)
        correct_delta=deltas[labels_t]
        wrong_delta=deltas[(labels_t+1) % len(eligible)]
        queries={
            "base_only":base_repr,
            "correct_affix_delta":base_repr+correct_delta,
            "wrong_affix_delta":base_repr+wrong_delta,
            "derived_spelling_query":model.encode_character_strings(derived_strings,device),
        }
        scores={name:F.normalize(query,dim=-1)@candidate_defs.T for name,query in queries.items()}
        metrics={name:ranking_metrics(value,targets_t) for name,value in scores.items()}
        true_scores={name:value.gather(1,targets_t[:,None]).squeeze(1) for name,value in scores.items()}
        correct_ranks=torch.tensor(metrics["correct_affix_delta"]["ranks"],device=device)
        comparisons={}
        for control in ("base_only","wrong_affix_delta"):
            control_ranks=torch.tensor(metrics[control]["ranks"],device=device)
            score_margin=true_scores["correct_affix_delta"]-true_scores[control]
            comparisons[control]={"correct_score_preference":float((score_margin>0).float().mean()),
                "mean_true_score_margin":float(score_margin.mean()),
                "correct_rank_improvement":float((correct_ranks<control_ranks).float().mean()),
                "mean_rank_change":float((control_ranks-correct_ranks).float().mean())}
        for i,example in enumerate(examples):
            example["ranks"]={name:int(metric["ranks"][i]) for name,metric in metrics.items()}
    for metric in metrics.values(): metric.pop("ranks")
    return {"eligible_affixes":eligible,"candidate_count":len(test_indices),"excluded_cross_split_pairs":excluded,
        "pair_counts":{part:{a:len(partitioned[part].get(a,[])) for a in eligible} for part in ("train","val","test")},
        "metrics":metrics,"comparisons":comparisons,"examples":examples}


def aggregate(rows,seeds,model_names):
    output={"seeds":seeds,"models":{}}
    for name in model_names:
        selected=[row["models"][name] for row in rows]; metrics={}; comparisons={}
        for condition in selected[0]["metrics"]:
            metrics[condition]={}
            for metric in ("mrr","hits_at_1","hits_at_5","median_rank","mean_rank"):
                values=[x["metrics"][condition][metric] for x in selected]
                metrics[condition][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
        for control in selected[0]["comparisons"]:
            comparisons[control]={}
            for metric in selected[0]["comparisons"][control]:
                values=[x["comparisons"][control][metric] for x in selected]
                comparisons[control][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
        output["models"][name]={"metrics":metrics,"comparisons":comparisons,
            "eligible_affixes_per_seed":[x["eligible_affixes"] for x in selected],
            "test_pairs_per_seed":[sum(x["pair_counts"]["test"].values()) for x in selected],
            "candidate_count_per_seed":[x["candidate_count"] for x in selected]}
    return output


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp14_compositional_reconstruction/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None)
    args=parser.parse_args(); config=load_config(args.config); seeds=args.seeds or config["seeds"]
    device=get_device(); graph=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(graph.entries.values())); strings={vocab.token_to_idx[w]:w for w in graph.words}
    checkpoints={"cnn_infonce":config["paths"]["exp11_checkpoints_dir"],"order_contrast":config["paths"]["exp12_checkpoints_dir"]}; rows=[]
    for seed in seeds:
        split,_=family_split(graph.words,seed,config["split"]["train_frac"],config["split"]["val_frac"]); models={}
        for name,directory in checkpoints.items():
            model=CharacterCNNCorruptionDetector(vocab,strings,dim=32,dropout=.3).to(device); load_checkpoint(model,Path(directory)/f"seed{seed}.pt",device)
            models[name]=evaluate_model(model,graph,vocab,split,config,device)
        row={**run_metadata(seed,config),"models":models}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    save_json_result(aggregate(rows,seeds,list(checkpoints)),Path(config["paths"]["results_dir"])/"aggregate.json")


if __name__=="__main__": main()

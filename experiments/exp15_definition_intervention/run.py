"""Retrain after destroying word-definition assignments while preserving inventories."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from data.adapter import load_default_lexicon
from data.loader import Entry
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import evaluate_retrieval
from experiments.exp9_morphology_audit.families import family_split
from experiments.exp12_order_contrast.run import train_order_contrast
from experiments.exp13_semantic_affix.run import evaluate_model as evaluate_affix_semantics
from experiments.exp14_compositional_reconstruction.run import evaluate_model as evaluate_reconstruction
from graph.build import LexiconGraph, build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.utils import get_device, load_checkpoint, run_metadata, save_json_result, set_seed


def deranged_assignment(indices, seed):
    source=list(indices); donors=list(indices); random.Random(seed).shuffle(donors)
    if len(donors)>1:
        # Repair fixed points deterministically; rotating all donors preserves the
        # exact multiset and guarantees no target keeps its own definition.
        for shift in range(len(donors)):
            candidate=donors[shift:]+donors[:shift]
            if all(a!=b for a,b in zip(source,candidate)): return dict(zip(source,candidate))
    raise ValueError("could not construct derangement")


def permuted_definition_graph(graph, split, seed):
    assignment={}
    assignment.update(deranged_assignment(split["train"],seed+150_000_000))
    assignment.update(deranged_assignment(split["val"],seed+151_000_000))
    entries=dict(graph.entries)
    for target_idx,donor_idx in assignment.items():
        target=graph.words[target_idx]; donor=graph.entries[graph.words[donor_idx]]
        entries[target]=Entry(word=target,definition=donor.definition,tokens=donor.tokens)
    return LexiconGraph(graph.words,graph.word_to_idx,graph.edges,entries),assignment


def summarize_model(model,graph,vocab,split,config,device,seed):
    affix=evaluate_affix_semantics(model,graph,vocab,split,config,device,seed)
    reconstruction=evaluate_reconstruction(model,graph,vocab,split,config,device)
    return {"retrieval_full":evaluate_retrieval(model,graph,vocab,split["test"],device,seed,len(split["test"])-1),
        "affix_semantics":affix,"reconstruction":reconstruction}


def aggregate(rows,seeds):
    output={"seeds":seeds,"worlds":{}}
    for world in ("normal","permuted_definitions"):
        selected=[row["worlds"][world] for row in rows]
        getters={
            "full_retrieval_mrr":lambda x:x["retrieval_full"]["mrr"],
            "full_retrieval_hits_at_1":lambda x:x["retrieval_full"]["hits_at_1"],
            "affix_canonical_accuracy":lambda x:x["affix_semantics"]["metrics"]["canonical_spelling_delta"]["accuracy"],
            "affix_canonical_over_moved":lambda x:x["affix_semantics"]["paired_preferences"]["moved_spelling_delta"]["canonical_preference"],
            "reconstruction_correct_mrr":lambda x:x["reconstruction"]["metrics"]["correct_affix_delta"]["mrr"],
            "reconstruction_base_mrr":lambda x:x["reconstruction"]["metrics"]["base_only"]["mrr"],
            "reconstruction_correct_over_wrong_score":lambda x:x["reconstruction"]["comparisons"]["wrong_affix_delta"]["correct_score_preference"],
        }
        output["worlds"][world]={"metrics":{}}
        for name,getter in getters.items():
            values=[getter(x) for x in selected]
            output["worlds"][world]["metrics"][name]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    output["intervention"]={}
    for metric in output["worlds"]["normal"]["metrics"]:
        normal=output["worlds"]["normal"]["metrics"][metric]["per_seed"]
        altered=output["worlds"]["permuted_definitions"]["metrics"][metric]["per_seed"]
        changes=[b-a for a,b in zip(normal,altered)]
        output["intervention"][metric]={"mean_change":float(np.mean(changes)),"per_seed_change":changes}
    return output


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp15_definition_intervention/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None)
    args=parser.parse_args(); config=load_config(args.config); seeds=args.seeds or config["seeds"]
    device=get_device(); graph=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(graph.entries.values())); strings={vocab.token_to_idx[w]:w for w in graph.words}; rows=[]
    for seed in seeds:
        set_seed(seed); split,_=family_split(graph.words,seed,config["split"]["train_frac"],config["split"]["val_frac"])
        normal=CharacterCNNCorruptionDetector(vocab,strings,dim=32,dropout=.3).to(device); load_checkpoint(normal,Path(config["paths"]["normal_checkpoints_dir"])/f"seed{seed}.pt",device)
        altered_graph,assignment=permuted_definition_graph(graph,split,seed)
        altered=CharacterCNNCorruptionDetector(vocab,strings,dim=32,dropout=.3)
        checkpoint=Path(config["paths"]["intervention_checkpoints_dir"])/f"seed{seed}.pt"
        training=train_order_contrast(altered,altered_graph,vocab,split["train"],split["val"],device,config["model"],checkpoint,seed); load_checkpoint(altered,checkpoint,device)
        row={**run_metadata(seed,config),"intervention":{"n_assignments":len(assignment),"n_fixed_points":sum(k==v for k,v in assignment.items()),"definition_inventory_preserved":True},
            "training":training,"worlds":{"normal":summarize_model(normal,graph,vocab,split,config,device,seed),"permuted_definitions":summarize_model(altered,graph,vocab,split,config,device,seed)}}
        rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    save_json_result(aggregate(rows,seeds),Path(config["paths"]["results_dir"])/"aggregate.json")


if __name__=="__main__": main()

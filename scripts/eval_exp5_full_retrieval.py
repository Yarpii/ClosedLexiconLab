"""Evaluate existing pure-InfoNCE checkpoints against every held-out definition."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import load_word_split
from experiments.exp5_graph_retrieval.run import evaluate_retrieval
from experiments.exp6_hard_retrieval.run import make_model
from graph.build import build_graph
from training.config import load_config
from training.utils import get_device, load_checkpoint, save_json_result


def main():
    config=load_config("experiments/exp6_hard_retrieval/config.yaml"); device=get_device()
    g=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(g.entries.values())); rows=[]
    for seed in config["seeds"]:
        split=load_word_split(g,Path(config["paths"]["splits_dir"])/f"exp2_seed{seed}.json")
        model,_=make_model(g,vocab,split,config["model"]); model=model.to(device)
        load_checkpoint(model,Path(config["paths"]["exp5_checkpoints_dir"])/"graph_infonce"/f"seed{seed}.pt",device)
        rows.append({"seed":seed,"retrieval_full":evaluate_retrieval(model,g,vocab,split["test"],device,seed,len(split["test"])-1)})
    aggregate={"protocol":"all 407 held-out definitions; existing pure-InfoNCE checkpoints","seeds":config["seeds"],"metrics":{}}
    for metric in ("mrr","hits_at_1","hits_at_5","hits_at_10"):
        values=[row["retrieval_full"][metric] for row in rows]
        aggregate["metrics"][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    save_json_result({"aggregate":aggregate,"per_seed":rows},Path(config["paths"]["results_dir"])/"exp5_pure_infonce_full_retrieval.json")


if __name__ == "__main__": main()

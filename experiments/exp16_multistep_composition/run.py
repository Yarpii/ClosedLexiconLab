"""Train on primitives/some pairs and evaluate unseen pairs and longer triples."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import evaluate_retrieval,train_infonce
from experiments.exp16_multistep_composition.microlexicon import build_microlexicon
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.utils import get_device,load_checkpoint,run_metadata,save_json_result,set_seed

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp16_multistep_composition/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None)
    args=parser.parse_args(); config=load_config(args.config); seeds=args.seeds or config["seeds"]; device=get_device(); rows=[]
    for seed in seeds:
        set_seed(seed); entries,parts,metadata=build_microlexicon(config["microlexicon"]["n_stems"],seed); graph=build_graph(entries); vocab=build_text_vocab(entries)
        strings={vocab.token_to_idx[w]:w for w in graph.words}; model=CharacterCNNCorruptionDetector(vocab,strings,dim=config["model"]["dim"],dropout=config["model"]["dropout"],definition_encoder_type=config["model"]["definition_encoder_type"])
        # build_graph sorts entries, so translate construction indices through words.
        construction_words=[entry.word for entry in entries]; translated={name:tuple(graph.word_to_idx[construction_words[i]] for i in ids) for name,ids in parts.items()}
        checkpoint=Path(config["paths"]["checkpoints_dir"])/f"seed{seed}.pt"; training=train_infonce(model,graph,vocab,translated["train"],translated["val"],device,config["model"],checkpoint); load_checkpoint(model,checkpoint,device)
        double=evaluate_retrieval(model,graph,vocab,translated["test_double"],device,seed,len(translated["test_double"])-1)
        triple=evaluate_retrieval(model,graph,vocab,translated["test_triple"],device,seed,len(translated["test_triple"])-1)
        row={**run_metadata(seed,config),"split_sizes":{k:len(v) for k,v in translated.items()},"training":training,"unseen_double":double,"unseen_triple":triple,"param_count":model.n_parameters()}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    aggregate={"seeds":seeds,"metrics":{}}
    for split in ("unseen_double","unseen_triple"):
        aggregate["metrics"][split]={}
        for metric in ("mrr","hits_at_1","hits_at_5"):
            values=[r[split][metric] for r in rows]; aggregate["metrics"][split][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    aggregate["split_sizes_per_seed"]=[r["split_sizes"] for r in rows]; save_json_result(aggregate,Path(config["paths"]["results_dir"])/"aggregate.json")
if __name__=="__main__":main()

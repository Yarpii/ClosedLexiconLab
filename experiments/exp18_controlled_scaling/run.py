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
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp18_controlled_scaling/config.yaml"); args=parser.parse_args(); config=load_config(args.config); device=get_device(); rows=[]
    for n in config["stem_counts"]:
      for seed in config["seeds"]:
        set_seed(seed); entries,parts,_=build_microlexicon(n,seed); graph=build_graph(entries); vocab=build_text_vocab(entries); words=[e.word for e in entries]; parts={k:tuple(graph.word_to_idx[words[i]] for i in v) for k,v in parts.items()}; strings={vocab.token_to_idx[w]:w for w in graph.words}; model=CharacterCNNCorruptionDetector(vocab,strings,dim=config["model"]["dim"],dropout=config["model"]["dropout"],definition_encoder_type="bigru"); checkpoint=Path(config["paths"]["checkpoints_dir"])/f"stems{n}_seed{seed}.pt"; training=train_infonce(model,graph,vocab,parts["train"],parts["val"],device,config["model"],checkpoint); load_checkpoint(model,checkpoint,device); result=evaluate_retrieval(model,graph,vocab,parts["test_triple"],device,seed,len(parts["test_triple"])-1); row={**run_metadata(seed,config),"n_stems":n,"n_train":len(parts["train"]),"triple":result,"training":training}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"stems{n}_seed{seed}.json")
    aggregate={"seeds":config["seeds"],"curve":{}}
    for n in config["stem_counts"]:
      selected=[r for r in rows if r["n_stems"]==n]; aggregate["curve"][str(n)]={"n_train":selected[0]["n_train"]}
      for metric in ("mrr","hits_at_1","hits_at_5"):
        values=[r["triple"][metric] for r in selected]; aggregate["curve"][str(n)][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    save_json_result(aggregate,Path(config["paths"]["results_dir"])/"aggregate.json")
if __name__=="__main__":main()

from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from data.text_vocab import build_text_vocab
from experiments.exp16_multistep_composition.microlexicon import build_microlexicon
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector,pad_token_batch
from training.config import load_config
from training.utils import get_device,load_checkpoint,run_metadata,save_json_result

def pair_scores(model,graph,vocab,queries,owners,device):
    words=torch.tensor([vocab.token_to_idx[graph.words[i]] for i in queries],device=device); defs=[vocab.encode(graph.entries[graph.words[i]].tokens) for i in owners]; padded,lengths=pad_token_batch(defs,vocab.pad_idx,device); model.eval()
    with torch.no_grad(): return model(words,padded,lengths)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp19_controlled_understanding/config.yaml"); args=parser.parse_args(); config=load_config(args.config); device=get_device(); rows=[]
    for seed in config["seeds"]:
        entries,parts,metadata=build_microlexicon(config["microlexicon"]["n_stems"],seed); graph=build_graph(entries); vocab=build_text_vocab(entries); construction=[e.word for e in entries]; translate={i:graph.word_to_idx[w] for i,w in enumerate(construction)}; key={(m["stem"],m["operations"]):translate[i] for i,m in metadata.items()}; test=[translate[i] for i in parts["test_triple"]]; reverse=[]; dropped=[]; wrong_stem=[]
        graph_meta={translate[i]:m for i,m in metadata.items()}
        stems=sorted({m["stem"] for m in metadata.values()})
        for idx in test:
            m=graph_meta[idx]; reverse.append(key[(m["stem"],tuple(reversed(m["operations"])))]); dropped.append(key[(m["stem"],m["operations"][:-1])]); other=stems[(stems.index(m["stem"])+1)%len(stems)]; wrong_stem.append(key[(other,m["operations"])])
        strings={vocab.token_to_idx[w]:w for w in graph.words}; model=CharacterCNNCorruptionDetector(vocab,strings,dim=32,dropout=.3,definition_encoder_type="bigru").to(device); load_checkpoint(model,Path(config["paths"]["retrieval_checkpoints_dir"])/f"seed{seed}.pt",device)
        true=pair_scores(model,graph,vocab,test,test,device); tasks={}
        for name,control in (("operation_order",reverse),("chain_completeness",dropped),("base_concept_binding",wrong_stem)):
            negative=pair_scores(model,graph,vocab,test,control,device); margin=true-negative; tasks[name]={"accuracy":float((margin>0).float().mean()),"mean_margin":float(margin.mean()),"n":len(test)}
        generation=json.loads((Path(config["paths"]["generation_results_dir"])/f"seed{seed}.json").read_text())["unseen_triple"]
        row={**run_metadata(seed,config),"tasks":tasks,"free_generation":{"exact_match":generation["exact_match"],"token_accuracy":generation["token_accuracy"]}}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    aggregate={"seeds":config["seeds"],"tasks":{}}
    for task in ("operation_order","chain_completeness","base_concept_binding"):
        values=[r["tasks"][task]["accuracy"] for r in rows]; aggregate["tasks"][task]={"accuracy":{"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values},"chance":.5}
    for metric in ("exact_match","token_accuracy"):
        values=[r["free_generation"][metric] for r in rows]; aggregate["tasks"]["free_generation_"+metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    save_json_result(aggregate,Path(config["paths"]["results_dir"])/"aggregate.json")
if __name__=="__main__":main()

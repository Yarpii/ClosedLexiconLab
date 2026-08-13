"""Train character InfoNCE after holding complete orthographic families out."""
from __future__ import annotations
import argparse,json,logging,random
from pathlib import Path
import numpy as np
import torch
from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import _generator,evaluate_retrieval,train_infonce
from experiments.exp8_evidence_attention.run import aggregate as aggregate_cells
from experiments.exp9_morphology_audit.families import family_key,family_split
from graph.build import build_graph
from models.corruption_model import EvidenceAttentionCorruptionDetector,pad_token_batch
from training.config import load_config
from training.corruption_eval import evaluate_corruption_detector
from training.metrics import compute_ranking_metrics
from training.utils import get_device,load_checkpoint,run_metadata,save_json_result,set_seed
logger=logging.getLogger(__name__)

def save_split(g,split,groups,path):
    payload={part:[g.words[i] for i in split[part]] for part in ("train","val","test")}
    payload["family_keys"]={part:sorted({family_key(g.words[i]) for i in split[part]}) for part in ("train","val","test")}
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(payload,indent=2))

def rank_examples(model,g,vocab,test_words,device,seed,n_examples=12):
    rng=random.Random(seed+90_000_000); chosen=rng.sample(list(test_words),min(n_examples,len(test_words)))
    definitions=[vocab.encode(g.entries[g.words[i]].tokens) for i in test_words]
    padded,lengths=pad_token_batch(definitions,vocab.pad_idx,device=device)
    model.eval(); out=[]
    with torch.no_grad(): def_repr=torch.nn.functional.normalize(model.encode_definition(padded,lengths),dim=-1)
    for target in chosen:
        word_id=torch.tensor([vocab.token_to_idx[g.words[target]]],device=device)
        with torch.no_grad(): word_repr=torch.nn.functional.normalize(model.encode_words(word_id),dim=-1); scores=(word_repr@def_repr.T).squeeze(0)
        top=torch.topk(scores,k=min(5,len(test_words))).indices.cpu().tolist(); true_pos=list(test_words).index(target); order=torch.argsort(scores,descending=True); rank=int((order==true_pos).nonzero()[0,0])+1
        out.append({"word":g.words[target],"family_key":family_key(g.words[target]),"true_rank":rank,"true_definition":" ".join(g.entries[g.words[target]].tokens),"top5":[{"definition_owner":g.words[test_words[pos]],"definition":" ".join(g.entries[g.words[test_words[pos]]].tokens),"score":float(scores[pos])} for pos in top]})
    return out

def run_cell(g,vocab,config,cell,seed,device):
    split,groups=family_split(g.words,seed,config["split"]["train_frac"],config["split"]["val_frac"]); save_split(g,split,groups,Path(config["paths"]["splits_dir"])/f"seed{seed}.json")
    set_seed(seed); assigned=list(g.words)
    if cell["shuffle_characters"]: random.Random(seed+91_000_000).shuffle(assigned)
    model=EvidenceAttentionCorruptionDetector(vocab,{vocab.token_to_idx[w]:assigned[i] for i,w in enumerate(g.words)},{},dim=config["model"]["dim"],dropout=config["model"]["dropout"],use_evidence=False)
    checkpoint=Path(config["paths"]["checkpoints_dir"])/cell["name"]/f"seed{seed}.pt"; training=train_infonce(model,g,vocab,split["train"],split["val"],device,config["model"],checkpoint); load_checkpoint(model,checkpoint,device)
    definition=evaluate_corruption_detector(model,g,vocab,split["test"],_generator(g,split["train"],split["test"],seed,2),("definition_swap",),device)["definition_swap"]["classification"]
    keysets={part:{family_key(g.words[i]) for i in split[part]} for part in split}
    return {**run_metadata(seed,config),"cell":cell,"split_sizes":{k:len(v) for k,v in split.items()},"n_families":len(groups),"family_key_intersections":{"train_val":len(keysets["train"]&keysets["val"]),"train_test":len(keysets["train"]&keysets["test"]),"val_test":len(keysets["val"]&keysets["test"])},"training":training,"definition_swap":definition,"retrieval_50":evaluate_retrieval(model,g,vocab,split["test"],device,seed,49),"retrieval_full":evaluate_retrieval(model,g,vocab,split["test"],device,seed,len(split["test"])-1),"ranked_examples":rank_examples(model,g,vocab,split["test"],device,seed,config["evaluation"]["examples_per_seed"]),"param_count":model.n_parameters()}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp9_morphology_audit/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None); args=parser.parse_args(); logging.basicConfig(level=logging.INFO,format="%(levelname)s %(name)s: %(message)s")
    config=load_config(args.config); seeds=args.seeds or config["seeds"]; device=get_device(); g=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(g.entries.values())); rows=[]
    for cell in config["cells"]:
        for seed in seeds:
            logger.info("=== morphology %s seed %d ===",cell["name"],seed); row=run_cell(g,vocab,config,cell,seed,device); rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/cell["name"]/f"seed{seed}.json")
    save_json_result(aggregate_cells(rows,config["cells"],seeds),Path(config["paths"]["results_dir"])/"aggregate.json")
if __name__=="__main__": main()

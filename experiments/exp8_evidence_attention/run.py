"""Compare character-only and separate-definition evidence attention."""
from __future__ import annotations
import argparse, logging, random
from pathlib import Path
import numpy as np
from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import load_word_split
from experiments.exp5_graph_retrieval.run import _generator,evaluate_retrieval,train_infonce
from experiments.exp8_evidence_attention.evidence import build_definition_evidence
from graph.build import build_graph
from models.corruption_model import EvidenceAttentionCorruptionDetector
from training.config import load_config
from training.corruption_eval import evaluate_corruption_detector
from training.utils import get_device,load_checkpoint,run_metadata,save_json_result,set_seed
logger=logging.getLogger(__name__)

def run_cell(g,vocab,config,cell,seed,device):
    set_seed(seed); cfg=config["model"]; split=load_word_split(g,Path(config["paths"]["splits_dir"])/f"exp2_seed{seed}.json")
    evidence,metadata=build_definition_evidence(g,vocab,split["train"],cfg["max_evidence"])
    assigned_words=list(g.words)
    if cell.get("shuffle_characters"):
        random.Random(seed+80_000_000).shuffle(assigned_words)
    word_strings={vocab.token_to_idx[word]:assigned_words[i] for i,word in enumerate(g.words)}
    model=EvidenceAttentionCorruptionDetector(vocab,word_strings,evidence,dim=cfg["dim"],dropout=cfg["dropout"],max_evidence=cfg["max_evidence"],max_tokens=cfg["max_evidence_tokens"],use_evidence=cell["use_evidence"])
    checkpoint=Path(config["paths"]["checkpoints_dir"])/cell["name"]/f"seed{seed}.pt"
    training=train_infonce(model,g,vocab,split["train"],split["val"],device,cfg,checkpoint); load_checkpoint(model,checkpoint,device)
    definition=evaluate_corruption_detector(model,g,vocab,split["test"],_generator(g,split["train"],split["test"],seed,2),("definition_swap",),device)["definition_swap"]["classification"]
    return {**run_metadata(seed,config),"cell":cell,"evidence_metadata":metadata,"training":training,"definition_swap":definition,"retrieval_50":evaluate_retrieval(model,g,vocab,split["test"],device,seed,49),"retrieval_full":evaluate_retrieval(model,g,vocab,split["test"],device,seed,len(split["test"])-1),"param_count":model.n_parameters()}

def aggregate(rows,cells,seeds):
    out={"seeds":seeds,"cells":{}}
    for cell in cells:
        selected=[r for r in rows if r["cell"]["name"]==cell["name"]]; metrics={}
        values={"definition_roc_auc":[r["definition_swap"]["roc_auc"] for r in selected],"retrieval_50_mrr":[r["retrieval_50"]["mrr"] for r in selected],"retrieval_full_mrr":[r["retrieval_full"]["mrr"] for r in selected],"retrieval_full_hits_at_1":[r["retrieval_full"]["hits_at_1"] for r in selected]}
        for name,v in values.items(): metrics[name]={"mean":float(np.mean(v)),"std":float(np.std(v)),"per_seed":v}
        out["cells"][cell["name"]]={"use_evidence":cell["use_evidence"],"shuffle_characters":cell.get("shuffle_characters",False),"param_count":selected[0]["param_count"],"metrics":metrics}
    return out

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp8_evidence_attention/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None); parser.add_argument("--cells",nargs="+",default=None); args=parser.parse_args(); logging.basicConfig(level=logging.INFO,format="%(levelname)s %(name)s: %(message)s")
    config=load_config(args.config); seeds=args.seeds or config["seeds"]; device=get_device(); g=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(g.entries.values())); rows=[]
    selected=[cell for cell in config["cells"] if args.cells is None or cell["name"] in args.cells]
    if not selected: raise ValueError("no configured cells selected")
    for cell in selected:
        for seed in seeds:
            logger.info("=== evidence attention %s seed %d ===",cell["name"],seed); row=run_cell(g,vocab,config,cell,seed,device); rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/cell["name"]/f"seed{seed}.json")
    name="aggregate.json" if args.cells is None else f"aggregate_{'_'.join(args.cells)}.json"
    save_json_result(aggregate(rows,selected,seeds),Path(config["paths"]["results_dir"])/name)
if __name__=="__main__": main()

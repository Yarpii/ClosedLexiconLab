from __future__ import annotations
import argparse,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from data.text_vocab import build_text_vocab
from experiments.exp16_multistep_composition.microlexicon import build_microlexicon
from experiments.exp17_definition_generation.run import DefinitionGenerator,batches,evaluate
from graph.build import build_graph
from training.config import load_config
from training.utils import EarlyStopping,get_device,load_checkpoint,run_metadata,save_checkpoint,save_json_result,set_seed

def teacher_forced_metrics(model,graph,vocab,indices,device):
    words,inputs,target=batches(graph,vocab,indices,model,device); model.eval()
    with torch.no_grad(): pred=model(words,inputs).argmax(-1)
    mask=target!=vocab.pad_idx
    return {"exact":float((((pred==target)|~mask).all(1)).float().mean()),
        "token":float(((pred==target)&mask).sum()/mask.sum())}

def scheduled_loss(model,words,target,probability):
    hidden=model.word.encode_words(words).unsqueeze(0); token=torch.full((len(words),1),model.bos,dtype=torch.long,device=words.device); losses=[]
    for step in range(target.shape[1]):
        out,hidden=model.gru(model.dec_embed(token),hidden); logits=model.out(out[:,-1]); gold=target[:,step]; losses.append(F.cross_entropy(logits,gold,ignore_index=model.vocab.pad_idx))
        predicted=logits.argmax(-1); choose=torch.rand(len(words),device=words.device)<probability; next_token=torch.where(choose,predicted,gold); token=next_token[:,None]
    return torch.stack(losses).mean()

def train_variant(model,graph,vocab,train_indices,val_indices,device,cfg,checkpoint,scheduled_probability=0.):
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"]); stopper=EarlyStopping(cfg["patience"]); train=batches(graph,vocab,train_indices,model,device); history=[]
    for epoch in range(cfg["max_epochs"]):
        model.train(); optimizer.zero_grad()
        if scheduled_probability: loss=scheduled_loss(model,train[0],train[2],scheduled_probability)
        else:
            logits=model(train[0],train[1]); loss=F.cross_entropy(logits.reshape(-1,model.size),train[2].reshape(-1),ignore_index=vocab.pad_idx)
        loss.backward(); optimizer.step(); val_result=evaluate(model,graph,vocab,val_indices,device); score=val_result["token_accuracy"]; history.append({"epoch":epoch,"loss":float(loss.detach()),"val_token":score})
        if stopper.step(score):save_checkpoint(model,checkpoint)
        if stopper.should_stop:break
    load_checkpoint(model,checkpoint,device); return {"n_epochs":len(history),"best_val_exact":stopper.best_score}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp20_decoder_diagnosis/config.yaml"); args=parser.parse_args(); config=load_config(args.config); device=get_device(); rows=[]
    for seed in config["seeds"]:
        set_seed(seed); entries,parts,_=build_microlexicon(config["microlexicon"]["n_stems"],seed); graph=build_graph(entries); vocab=build_text_vocab(entries); words=[e.word for e in entries]; parts={k:tuple(graph.word_to_idx[words[i]] for i in ids) for k,ids in parts.items()}; strings={vocab.token_to_idx[w]:w for w in graph.words}; triples=list(parts["test_triple"]); random.Random(seed+200).shuffle(triples); n=len(triples); triple_train=tuple(triples[:n//2]); triple_val=tuple(triples[n//2:n*2//3]); triple_test=tuple(triples[n*2//3:]); output={}
        baseline=DefinitionGenerator(vocab,strings,32,.2).to(device); load_checkpoint(baseline,Path(config["paths"]["baseline_checkpoints_dir"])/f"seed{seed}.pt",device); output["short_teacher_forcing"]={"free":evaluate(baseline,graph,vocab,parts["test_triple"],device),"teacher_forced":teacher_forced_metrics(baseline,graph,vocab,parts["test_triple"],device)}
        for name,scheduled in (("short_scheduled_sampling",.1),("length_matched_teacher_forcing",0.)):
            set_seed(seed); model=DefinitionGenerator(vocab,strings,32,.2).to(device); train_indices=parts["train"] if scheduled else parts["train"]+triple_train; val_indices=parts["val"] if scheduled else triple_val; test_indices=parts["test_triple"] if scheduled else triple_test; checkpoint=Path(config["paths"]["checkpoints_dir"])/name/f"seed{seed}.pt"; training=train_variant(model,graph,vocab,train_indices,val_indices,device,config["model"],checkpoint,scheduled)
            output[name]={"training":training,"free":evaluate(model,graph,vocab,test_indices,device),"teacher_forced":teacher_forced_metrics(model,graph,vocab,test_indices,device)}
        row={**run_metadata(seed,config),"variants":output}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    aggregate={"seeds":config["seeds"],"variants":{}}
    for variant in rows[0]["variants"]:
        aggregate["variants"][variant]={}
        for metric,getter in {"free_exact":lambda x:x["free"]["exact_match"],"free_token":lambda x:x["free"]["token_accuracy"],"teacher_forced_exact":lambda x:x["teacher_forced"]["exact"],"teacher_forced_token":lambda x:x["teacher_forced"]["token"]}.items():
            values=[getter(r["variants"][variant]) for r in rows]; aggregate["variants"][variant][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    save_json_result(aggregate,Path(config["paths"]["results_dir"])/"aggregate.json")
if __name__=="__main__":main()

"""Autoregressively generate unseen operation-sequence definitions."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from data.text_vocab import build_text_vocab
from experiments.exp16_multistep_composition.microlexicon import build_microlexicon
from graph.build import build_graph
from models.corruption_model import CharacterCNNCorruptionDetector
from training.config import load_config
from training.utils import EarlyStopping,get_device,run_metadata,save_checkpoint,load_checkpoint,save_json_result,set_seed

class DefinitionGenerator(nn.Module):
    def __init__(self,vocab,strings,dim=32,dropout=.2):
        super().__init__(); self.vocab=vocab; self.bos=vocab.size; self.eos=vocab.size+1; self.size=vocab.size+2
        self.word=CharacterCNNCorruptionDetector(vocab,strings,dim=dim,dropout=dropout)
        self.dec_embed=nn.Embedding(self.size,dim,padding_idx=vocab.pad_idx); self.gru=nn.GRU(dim,dim,batch_first=True); self.out=nn.Linear(dim,self.size)
    def forward(self,word_ids,decoder_input):
        hidden=self.word.encode_words(word_ids).unsqueeze(0); output,_=self.gru(self.dec_embed(decoder_input),hidden); return self.out(output)
    def generate(self,word_ids,max_len=6):
        hidden=self.word.encode_words(word_ids).unsqueeze(0); token=torch.full((len(word_ids),1),self.bos,dtype=torch.long,device=word_ids.device); generated=[]
        for _ in range(max_len):
            out,hidden=self.gru(self.dec_embed(token),hidden); token=self.out(out[:,-1:]).argmax(-1); generated.append(token[:,0])
        return torch.stack(generated,dim=1)

def batches(graph,vocab,indices,model,device):
    words=torch.tensor([vocab.token_to_idx[graph.words[i]] for i in indices],device=device); seq=[]
    for i in indices: seq.append(vocab.encode(graph.entries[graph.words[i]].tokens)+[model.eos])
    length=max(map(len,seq)); target=torch.full((len(seq),length),vocab.pad_idx,dtype=torch.long,device=device)
    for row,ids in enumerate(seq): target[row,:len(ids)]=torch.tensor(ids,device=device)
    inp=torch.full_like(target,vocab.pad_idx); inp[:,0]=model.bos; inp[:,1:]=target[:,:-1]
    return words,inp,target

def evaluate(model,graph,vocab,indices,device):
    words,_,target=batches(graph,vocab,indices,model,device); model.eval()
    with torch.no_grad(): pred=model.generate(words,target.shape[1])
    mask=target!=vocab.pad_idx; token=float(((pred==target)&mask).sum()/mask.sum()); exact=float((((pred==target)|~mask).all(1)).float().mean())
    operation_mask=mask.clone(); operation_mask[:,0]=False
    operation=float(((pred==target)&operation_mask).sum()/operation_mask.sum())
    examples=[]
    for j,i in enumerate(indices[:12]):
        def decode(row):
            return [vocab.idx_to_token[x] if x<vocab.size else "<eos>" for x in row if x not in (vocab.pad_idx,model.bos)]
        examples.append({"word":graph.words[i],"target":decode(target[j].tolist()),"generated":decode(pred[j].tolist())})
    return {"exact_match":exact,"token_accuracy":token,"operation_token_accuracy":operation,"n":len(indices),"examples":examples}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="experiments/exp17_definition_generation/config.yaml"); parser.add_argument("--seeds",type=int,nargs="+",default=None)
    args=parser.parse_args(); config=load_config(args.config); seeds=args.seeds or config["seeds"]; device=get_device(); rows=[]
    for seed in seeds:
        set_seed(seed); entries,parts,_=build_microlexicon(config["microlexicon"]["n_stems"],seed); graph=build_graph(entries); vocab=build_text_vocab(entries); construction=[e.word for e in entries]; parts={k:tuple(graph.word_to_idx[construction[i]] for i in v) for k,v in parts.items()}; strings={vocab.token_to_idx[w]:w for w in graph.words}
        model=DefinitionGenerator(vocab,strings,config["model"]["dim"],config["model"]["dropout"]).to(device); optimizer=torch.optim.Adam(model.parameters(),lr=config["model"]["lr"],weight_decay=config["model"]["weight_decay"]); stopper=EarlyStopping(config["model"]["patience"]); checkpoint=Path(config["paths"]["checkpoints_dir"])/f"seed{seed}.pt"; train=batches(graph,vocab,parts["train"],model,device); val=batches(graph,vocab,parts["val"],model,device); history=[]
        for epoch in range(config["model"]["max_epochs"]):
            model.train(); optimizer.zero_grad(); logits=model(train[0],train[1]); loss=F.cross_entropy(logits.reshape(-1,model.size),train[2].reshape(-1),ignore_index=vocab.pad_idx); loss.backward(); optimizer.step(); val_result=evaluate(model,graph,vocab,parts["val"],device); history.append({"epoch":epoch,"train_loss":float(loss.detach()),"val_exact":val_result["exact_match"]})
            if stopper.step(val_result["exact_match"]): save_checkpoint(model,checkpoint)
            if stopper.should_stop: break
        load_checkpoint(model,checkpoint,device); row={**run_metadata(seed,config),"training":{"n_epochs":len(history),"best_val_exact":stopper.best_score,"history":history},"unseen_double":evaluate(model,graph,vocab,parts["test_double"],device),"unseen_triple":evaluate(model,graph,vocab,parts["test_triple"],device)}; rows.append(row); save_json_result(row,Path(config["paths"]["results_dir"])/f"seed{seed}.json")
    aggregate={"seeds":seeds,"metrics":{}}
    for split in ("unseen_double","unseen_triple"):
        aggregate["metrics"][split]={}
        for metric in ("exact_match","token_accuracy","operation_token_accuracy"):
            values=[r[split][metric] for r in rows]; aggregate["metrics"][split][metric]={"mean":float(np.mean(values)),"std":float(np.std(values)),"per_seed":values}
    save_json_result(aggregate,Path(config["paths"]["results_dir"])/"aggregate.json")
if __name__=="__main__":main()

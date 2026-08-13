"""Plot the spelling control and definition-evidence attention ablation."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt

def load(path): return json.loads(Path(path).read_text())
def main():
    main=load("results/exp8_evidence_attention/aggregate.json")["cells"]
    shuffled=load("results/exp8_evidence_attention/aggregate_shuffled_char_infonce.json")["cells"]
    cells={**main,**shuffled}; keys=["shuffled_char_infonce","char_infonce","evidence_attention"]
    labels=["Shuffled\nspelling","Real\nspelling","Spelling +\nevidence attention"]
    colors=["#7f7f7f","#2ca02c","#9467bd"]
    fig,axes=plt.subplots(1,2,figsize=(11,5)); x=range(3)
    auc=[cells[k]["metrics"]["definition_roc_auc"]["mean"] for k in keys]; aucstd=[cells[k]["metrics"]["definition_roc_auc"]["std"] for k in keys]
    axes[0].bar(x,auc,yerr=aucstd,capsize=4,color=colors); axes[0].axhline(.5,color="black",linestyle="--",linewidth=1); axes[0].set_xticks(list(x),labels); axes[0].set_ylim(.47,.70); axes[0].set_ylabel("Definition-swap ROC-AUC"); axes[0].set_title("Real word form carries transferable meaning"); axes[0].grid(axis="y",alpha=.2)
    mrr=[cells[k]["metrics"]["retrieval_full_mrr"]["mean"] for k in keys]; hits=[cells[k]["metrics"]["retrieval_full_hits_at_1"]["mean"] for k in keys]; width=.36
    axes[1].bar([i-width/2 for i in x],mrr,width,label="MRR",color="#1f77b4"); axes[1].bar([i+width/2 for i in x],hits,width,label="Hits@1",color="#ff7f0e"); axes[1].axhline(sum(1/i for i in range(1,408))/407,color="#1f77b4",linestyle="--",linewidth=1,label="random MRR"); axes[1].set_xticks(list(x),labels); axes[1].set_ylabel("407-way retrieval"); axes[1].set_title("Spelling gives a large full-retrieval gain"); axes[1].legend(fontsize=8); axes[1].grid(axis="y",alpha=.2)
    fig.suptitle("Experiment 8: morphology is the strongest inductive bridge so far",fontsize=14); fig.tight_layout(); out=Path("results/exp8_evidence_attention/evidence_attention_summary.png"); out.parent.mkdir(parents=True,exist_ok=True); fig.savefig(out,dpi=180,bbox_inches="tight"); plt.close(fig)
if __name__=="__main__": main()

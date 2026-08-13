"""Plot random-split versus family-split character retrieval."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt

def load(path): return json.loads(Path(path).read_text())
def main():
    exp8=load("results/exp8_evidence_attention/aggregate.json")["cells"]["char_infonce"]["metrics"]
    exp9=load("results/exp9_morphology_audit/aggregate.json")["cells"]
    real=exp9["real_spelling"]["metrics"]; shuffled=exp9["shuffled_spelling"]["metrics"]
    names=["Random split\nreal spelling","Family split\nreal spelling","Family split\nshuffled spelling"]
    colors=["#2ca02c","#1f77b4","#7f7f7f"]; x=range(3); fig,axes=plt.subplots(1,2,figsize=(11,5))
    auc=[exp8["definition_roc_auc"]["mean"],real["definition_roc_auc"]["mean"],shuffled["definition_roc_auc"]["mean"]]; std=[exp8["definition_roc_auc"]["std"],real["definition_roc_auc"]["std"],shuffled["definition_roc_auc"]["std"]]
    axes[0].bar(x,auc,yerr=std,capsize=4,color=colors); axes[0].axhline(.5,color="black",linestyle="--",linewidth=1); axes[0].set_xticks(list(x),names); axes[0].set_ylim(.47,.70); axes[0].set_ylabel("Definition-swap ROC-AUC"); axes[0].set_title("Family holdout reduces but does not erase transfer"); axes[0].grid(axis="y",alpha=.2)
    mrr=[exp8["retrieval_full_mrr"]["mean"],real["retrieval_full_mrr"]["mean"],shuffled["retrieval_full_mrr"]["mean"]]; hits=[exp8["retrieval_full_hits_at_1"]["mean"],real["retrieval_full_hits_at_1"]["mean"],shuffled["retrieval_full_hits_at_1"]["mean"]]; width=.36
    axes[1].bar([i-width/2 for i in x],mrr,width,label="MRR"); axes[1].bar([i+width/2 for i in x],hits,width,label="Hits@1"); axes[1].axhline(sum(1/i for i in range(1,408))/407,color="#1f77b4",linestyle="--",linewidth=1,label="random MRR"); axes[1].set_xticks(list(x),names); axes[1].set_ylabel("407-way retrieval"); axes[1].set_title("Signal survives disjoint orthographic families"); axes[1].legend(fontsize=8); axes[1].grid(axis="y",alpha=.2)
    fig.suptitle("Experiment 9: morphology helps beyond simple family memorization",fontsize=14); fig.tight_layout(); out=Path("results/exp9_morphology_audit/morphology_audit.png"); out.parent.mkdir(parents=True,exist_ok=True); fig.savefig(out,dpi=180,bbox_inches="tight"); plt.close(fig)
if __name__=="__main__": main()

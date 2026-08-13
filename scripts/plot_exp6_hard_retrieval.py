"""Plot full-retrieval and objective-gradient diagnostics."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt

def load(path): return json.loads(Path(path).read_text())

def main():
    hard=load("results/exp6_hard_retrieval/aggregate.json")
    pure=load("results/exp6_hard_retrieval/exp5_pure_infonce_full_retrieval.json")["aggregate"]["metrics"]
    random_mrr=sum(1/i for i in range(1,408))/407
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    names=["Random","Pure InfoNCE","Hard InfoNCE"]
    mrr=[random_mrr,pure["mrr"]["mean"],hard["retrieval_full"]["mrr"]["mean"]]
    hits=[1/407,pure["hits_at_1"]["mean"],hard["retrieval_full"]["hits_at_1"]["mean"]]
    x=range(3); width=.36
    axes[0].bar([i-width/2 for i in x],mrr,width,label="MRR")
    axes[0].bar([i+width/2 for i in x],hits,width,label="Hits@1")
    axes[0].set_xticks(list(x),names); axes[0].set_ylabel("407-way retrieval")
    axes[0].set_title("Hard weighting weakens the small signal"); axes[0].legend(); axes[0].grid(axis="y",alpha=.2)
    groups=["all_parameters","character_and_word_encoder","graph_layers","definition_embedding"]
    labels=["All","Character/word","Graph layers","Definition embedding"]
    vals=[hard["gradient_cosine"][g]["mean"] for g in groups]
    axes[1].bar(labels,vals,color=["#1f77b4","#ff7f0e","#2ca02c","#9467bd"])
    axes[1].axhline(0,color="black",linewidth=1); axes[1].set_ylim(-.1,.65)
    axes[1].set_ylabel("cosine(gradient BCE, gradient InfoNCE)")
    axes[1].set_title("Graph gradients are weakly aligned, not opposed")
    axes[1].tick_params(axis="x",rotation=20); axes[1].grid(axis="y",alpha=.2)
    fig.suptitle("Experiment 6: objective dominance rather than direct gradient conflict",fontsize=14)
    fig.tight_layout(); out=Path("results/exp6_hard_retrieval/hard_retrieval_summary.png"); out.parent.mkdir(parents=True,exist_ok=True); fig.savefig(out,dpi=180,bbox_inches="tight"); plt.close(fig)

if __name__=="__main__": main()

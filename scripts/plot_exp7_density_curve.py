"""Plot lexicon density against coverage and retrieval performance."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    p=json.loads(Path("results/exp7_density_curve/aggregate.json").read_text())
    tags=list(p["curve"]); rows=[p["curve"][tag] for tag in tags]
    x=range(len(tags)); fig,axes=plt.subplots(1,2,figsize=(12,5))
    incoming=[r["mean_incoming_references"]["mean"] for r in rows]
    zero=[100*r["zero_context_fraction"]["mean"] for r in rows]
    ax=axes[0]; ax2=ax.twinx()
    ax.plot(x,incoming,marker="o",linewidth=2,label="mean incoming references",color="#1f77b4")
    ax2.plot(x,zero,marker="s",linewidth=2,label="zero-context words",color="#d62728")
    ax.set_xticks(list(x),tags); ax.set_ylabel("Mean incoming references",color="#1f77b4")
    ax2.set_ylabel("Zero-context test words (%)",color="#d62728"); ax.set_title("Coverage changes substantially"); ax.grid(alpha=.2)
    handles=h1+h2 if (h1:=ax.get_lines()) and (h2:=ax2.get_lines()) else []
    ax.legend(handles,[h.get_label() for h in handles],fontsize=8,loc="center right")
    full=[r["retrieval_full_mrr"]["mean"] for r in rows]; fullstd=[r["retrieval_full_mrr"]["std"] for r in rows]
    r50=[r["retrieval_50_mrr"]["mean"] for r in rows]; r50std=[r["retrieval_50_mrr"]["std"] for r in rows]
    axes[1].errorbar(x,full,yerr=fullstd,marker="o",capsize=4,label="407-way MRR")
    axes[1].errorbar(x,r50,yerr=r50std,marker="s",capsize=4,label="50-way MRR")
    axes[1].axhline(sum(1/i for i in range(1,408))/407,color="#1f77b4",linestyle="--",linewidth=1,label="407-way random")
    axes[1].axhline(sum(1/i for i in range(1,51))/50,color="#ff7f0e",linestyle=":",linewidth=1,label="50-way random")
    axes[1].set_xticks(list(x),tags); axes[1].set_ylabel("MRR"); axes[1].set_title("Retrieval does not follow coverage"); axes[1].grid(alpha=.2); axes[1].legend(fontsize=8)
    fig.suptitle("Experiment 7: more reference edges alone do not unlock retrieval",fontsize=14); fig.tight_layout()
    out=Path("results/exp7_density_curve/density_curve.png"); out.parent.mkdir(parents=True,exist_ok=True); fig.savefig(out,dpi=180,bbox_inches="tight"); plt.close(fig)

if __name__=="__main__": main()

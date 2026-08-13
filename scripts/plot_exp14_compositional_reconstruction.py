"""Plot compositional definition reconstruction against matched controls."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


data=json.loads(Path("results/exp14_compositional_reconstruction/aggregate.json").read_text())
model=data["models"]["order_contrast"]
conditions=["base_only","correct_affix_delta","wrong_affix_delta","derived_spelling_query"]
labels=["Base only","Base + correct\naffix delta","Base + wrong\naffix delta","Derived spelling\nquery"]
fig,axes=plt.subplots(1,2,figsize=(11,4.7))
mrr=[model["metrics"][c]["mrr"]["mean"] for c in conditions]
mrr_err=[model["metrics"][c]["mrr"]["std"] for c in conditions]
axes[0].bar(labels,mrr,yerr=mrr_err,capsize=4,color=["#8c8c8c","#4472c4","#c00000","#70ad47"])
axes[0].axhline(sum(1/i for i in range(1,408))/407,color="black",linestyle="--",label="407-way random MRR")
axes[0].set_ylabel("MRR"); axes[0].set_title("Hidden derived-definition retrieval"); axes[0].legend(fontsize=8)
controls=["base_only","wrong_affix_delta"]
score=[model["comparisons"][c]["correct_score_preference"]["mean"] for c in controls]
rank=[model["comparisons"][c]["correct_rank_improvement"]["mean"] for c in controls]
x=[0,1]; width=.36
axes[1].bar([i-width/2 for i in x],score,width,label="Higher true score")
axes[1].bar([i+width/2 for i in x],rank,width,label="Better true rank")
axes[1].axhline(.5,color="black",linestyle="--",label="pair chance")
axes[1].set_xticks(x,["vs base only","vs wrong affix"]); axes[1].set_ylim(.45,.9)
axes[1].set_ylabel("Fraction of held-out pairs"); axes[1].set_title("Correct composition wins per pair"); axes[1].legend(fontsize=8)
fig.suptitle("Experiment 14: compositional definition reconstruction")
fig.tight_layout(); output=Path("results/exp14_compositional_reconstruction/compositional_reconstruction.png")
fig.savefig(output,dpi=180,bbox_inches="tight"); print(output)

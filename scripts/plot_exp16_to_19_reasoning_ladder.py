"""Plot the controlled reasoning ladder from Experiments 16--19."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

def load(path): return json.loads(Path(path).read_text())
x16=load("results/exp16_multistep_composition/aggregate.json"); x17=load("results/exp17_definition_generation/aggregate.json"); x18=load("results/exp18_controlled_scaling/aggregate.json"); x19=load("results/exp19_controlled_understanding/aggregate.json")
fig,axes=plt.subplots(2,2,figsize=(12,9))
axes[0,0].bar(["Unseen doubles","Unseen triples"],[x16["metrics"][k]["mrr"]["mean"] for k in ("unseen_double","unseen_triple")],color=["#4472c4","#ed7d31"]); axes[0,0].set_ylim(0,1); axes[0,0].set_ylabel("MRR"); axes[0,0].set_title("Retrieval composition")
axes[0,1].bar(["Unseen doubles","Longer triples"],[x17["metrics"][k]["exact_match"]["mean"] for k in ("unseen_double","unseen_triple")],color=["#4472c4","#ed7d31"]); axes[0,1].set_ylim(0,1); axes[0,1].set_ylabel("Exact generated definition"); axes[0,1].set_title("Free generation exposes the limit")
counts=[int(k) for k in x18["curve"]]; means=[x18["curve"][str(k)]["mrr"]["mean"] for k in counts]; errors=[x18["curve"][str(k)]["mrr"]["std"] for k in counts]; axes[1,0].errorbar(counts,means,yerr=errors,marker="o",capsize=4); axes[1,0].set_xlabel("Synthetic base concepts"); axes[1,0].set_ylabel("Triple MRR"); axes[1,0].set_title("Controlled scale: positive but non-monotonic")
tasks=["operation_order","chain_completeness","base_concept_binding"]; labels=["Order","Complete chain","Base binding"]; values=[x19["tasks"][t]["accuracy"]["mean"] for t in tasks]; errors=[x19["tasks"][t]["accuracy"]["std"] for t in tasks]; axes[1,1].bar(labels,values,yerr=errors,capsize=4,color=["#70ad47","#5b9bd5","#a5a5a5"]); axes[1,1].axhline(.5,color="black",linestyle="--",label="chance"); axes[1,1].set_ylim(.45,1.05); axes[1,1].set_ylabel("Pair accuracy"); axes[1,1].set_title("Controlled comprehension battery"); axes[1,1].legend()
fig.suptitle("Experiments 16–19: from composition to controlled understanding"); fig.tight_layout(); output=Path("results/exp19_controlled_understanding/reasoning_ladder.png"); fig.savefig(output,dpi=180,bbox_inches="tight"); print(output)

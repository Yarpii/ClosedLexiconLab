"""Plot the causal effect of preserving versus permuting definition assignments."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


data=json.loads(Path("results/exp15_definition_intervention/aggregate.json").read_text())
worlds=data["worlds"]; names=["Normal definitions","Permuted assignments"]
fig,axes=plt.subplots(1,3,figsize=(13,4.5))
specs=[
    ("full_retrieval_mrr","Full 407-way retrieval","MRR",.0162),
    ("affix_canonical_accuracy","Semantic affix classification","Accuracy",None),
    ("reconstruction_correct_mrr","Compositional reconstruction","MRR",.0162),
]
for ax,(metric,title,ylabel,chance) in zip(axes,specs):
    values=[worlds[w]["metrics"][metric]["mean"] for w in ("normal","permuted_definitions")]
    errors=[worlds[w]["metrics"][metric]["std"] for w in ("normal","permuted_definitions")]
    ax.bar(names,values,yerr=errors,capsize=4,color=["#4472c4","#c00000"])
    if chance is not None: ax.axhline(chance,color="black",linestyle="--",label="random MRR"); ax.legend(fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.tick_params(axis="x",rotation=12)
axes[1].axhspan(.25,1/3,color="black",alpha=.08,label="3/4-way chance range"); axes[1].legend(fontsize=8)
fig.suptitle("Experiment 15: definition-assignment intervention")
fig.tight_layout(); output=Path("results/exp15_definition_intervention/definition_intervention.png")
fig.savefig(output,dpi=180,bbox_inches="tight"); print(output)

"""Plot data-derived semantic affix transfer and matched position controls."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


data=json.loads(Path("results/exp13_semantic_affix/aggregate.json").read_text())
model=data["models"]["order_contrast"]
fig,axes=plt.subplots(1,2,figsize=(11,4.7))
metrics=["definition_delta_oracle","canonical_spelling_delta","moved_spelling_delta","shuffled_spelling_delta","wrong_label_prototype"]
labels=["Definition\ndelta","Canonical\nspelling","Affix\nmoved","Letters\nshuffled","Wrong\nlabel"]
values=[model["metrics"][m]["accuracy"]["mean"] for m in metrics]
errors=[model["metrics"][m]["accuracy"]["std"] for m in metrics]
axes[0].bar(labels,values,yerr=errors,capsize=4,color=["#8c8c8c","#4472c4","#ed7d31","#70ad47","#c00000"])
axes[0].axhline(sum(model["chance_accuracy_per_seed"])/3,color="black",linestyle="--",label="mean chance")
axes[0].set_ylim(0,1.08); axes[0].set_ylabel("Affix-prototype accuracy"); axes[0].set_title("Held-out real base/derived pairs"); axes[0].legend(fontsize=8)
controls=["moved_spelling_delta","shuffled_spelling_delta"]
preferences=[model["paired_preferences"][c]["canonical_preference"]["mean"] for c in controls]
pref_err=[model["paired_preferences"][c]["canonical_preference"]["std"] for c in controls]
axes[1].bar(["Canonical > moved","Canonical > shuffled"],preferences,yerr=pref_err,capsize=4,color=["#ed7d31","#70ad47"])
axes[1].axhline(.5,color="black",linestyle="--",label="pair chance")
axes[1].set_ylim(.45,1.04); axes[1].set_ylabel("Correct-prototype score preference")
axes[1].set_title("Matched semantic-position test"); axes[1].legend(fontsize=8)
fig.suptitle("Experiment 13: data-derived semantic affix transfer")
fig.tight_layout(); output=Path("results/exp13_semantic_affix/semantic_affix.png")
fig.savefig(output,dpi=180,bbox_inches="tight"); print(output)

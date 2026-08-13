"""Plot family-split retrieval and nonce-order results for Experiment 11."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path):
    return json.loads(Path(path).read_text())


mean = load("results/exp9_morphology_audit/aggregate.json")["cells"]["real_spelling"]["metrics"]
cnn = load("results/exp11_character_cnn/aggregate.json")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

names = ["Character mean", "Character CNN"]
auc = [mean["definition_roc_auc"]["mean"], cnn["metrics"]["definition_roc_auc"]["mean"]]
auc_std = [mean["definition_roc_auc"]["std"], cnn["metrics"]["definition_roc_auc"]["std"]]
mrr = [mean["retrieval_full_mrr"]["mean"], cnn["metrics"]["retrieval_full_mrr"]["mean"]]
width = 0.34
x = [0, 1]
axes[0].bar([i-width/2 for i in x], auc, width, yerr=auc_std, capsize=4, label="Definition AUC")
axes[0].bar([i+width/2 for i in x], mrr, width, label="407-way MRR")
axes[0].set_xticks(x, names)
axes[0].set_ylim(0, 0.75)
axes[0].set_title("Family-split generalization")
axes[0].legend()

variants = ["canonical", "moved", "shuffled"]
labels = ["Canonical", "Affix moved", "Letters shuffled"]
values = [cnn["nonce"][v]["accuracy"]["mean"] for v in variants]
errors = [cnn["nonce"][v]["accuracy"]["std"] for v in variants]
axes[1].bar(labels, values, yerr=errors, capsize=4, color=["#4472c4", "#ed7d31", "#70ad47"])
axes[1].axhline(0.2, color="black", linestyle="--", label="chance")
axes[1].set_ylim(0, 0.6)
axes[1].set_ylabel("5-way affix-meaning accuracy")
axes[1].set_title("CNN responds to character order")
axes[1].legend()

fig.suptitle("Experiment 11: order-sensitive character CNN")
fig.tight_layout()
output = Path("results/exp11_character_cnn/character_cnn.png")
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180, bbox_inches="tight")
print(output)

"""Plot real-word and nonce controls for bidirectional order contrast."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


data = json.loads(Path("results/exp12_order_contrast/aggregate.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
controls = ["shuffled", "reversed"]
labels = ["Same-letter shuffle", "Reversed spelling"]
x = range(2); width = 0.36
baseline = [data["baseline_real_order"][c]["pair_accuracy"]["mean"] for c in controls]
trained = [data["real_order"][c]["pair_accuracy"]["mean"] for c in controls]
base_err = [data["baseline_real_order"][c]["pair_accuracy"]["std"] for c in controls]
train_err = [data["real_order"][c]["pair_accuracy"]["std"] for c in controls]
axes[0].bar([i-width/2 for i in x], baseline, width, yerr=base_err, capsize=4, label="CNN InfoNCE")
axes[0].bar([i+width/2 for i in x], trained, width, yerr=train_err, capsize=4, label="+ order contrast")
axes[0].axhline(.5, color="black", linestyle="--", label="pair chance")
axes[0].set_xticks(list(x), labels); axes[0].set_ylim(.45,.80)
axes[0].set_ylabel("Correct spelling pair accuracy"); axes[0].set_title("Real held-out family words")
axes[0].legend(fontsize=8)

variants = ["canonical", "moved", "shuffled"]
labels = ["Canonical", "Affix moved", "Letters shuffled"]
values = [data["nonce"][v]["accuracy"]["mean"] for v in variants]
errors = [data["nonce"][v]["accuracy"]["std"] for v in variants]
axes[1].bar(labels, values, yerr=errors, capsize=4, color=["#4472c4", "#ed7d31", "#70ad47"])
axes[1].axhline(.2, color="black", linestyle="--", label="5-way chance")
axes[1].set_ylim(0,.62); axes[1].set_ylabel("Affix-meaning accuracy")
axes[1].set_title("Nonce morphology remains partly unresolved"); axes[1].legend(fontsize=8)
fig.suptitle("Experiment 12: matched order-contrastive training")
fig.tight_layout(); output=Path("results/exp12_order_contrast/order_contrast.png")
fig.savefig(output,dpi=180,bbox_inches="tight"); print(output)

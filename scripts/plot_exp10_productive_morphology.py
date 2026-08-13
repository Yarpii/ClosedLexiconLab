"""Plot nonce-affix forced-choice results and their order controls."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


path = Path("results/exp10_productive_morphology/aggregate.json")
data = json.loads(path.read_text())
labels = ["canonical", "affix moved", "letters shuffled"]
keys = ["canonical", "moved", "shuffled"]
means = [data["metrics"][key]["accuracy"]["mean"] for key in keys]
stds = [data["metrics"][key]["accuracy"]["std"] for key in keys]
fig, ax = plt.subplots(figsize=(7.2, 4.5))
ax.bar(labels, means, yerr=stds, capsize=5, color=["#4472c4", "#ed7d31", "#70ad47"])
ax.axhline(data["task"]["chance_accuracy"], color="black", linestyle="--", label="chance")
ax.set_ylim(0, max(0.55, max(means) + 0.1))
ax.set_ylabel("5-way affix-meaning accuracy")
ax.set_title("Nonce morphology audit: character order is invisible")
ax.legend()
fig.tight_layout()
output = path.parent / "productive_morphology.png"
fig.savefig(output, dpi=180)
print(output)

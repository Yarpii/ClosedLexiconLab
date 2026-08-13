"""Plot graph-context corruption and retrieval results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    exp2 = load("results/exp2_corruption_detection/exp2_aggregate.json")["aggregate"]
    base = load("results/exp5_graph_retrieval/aggregate.json")["cells"]
    infonce = load("results/exp5_graph_retrieval/aggregate_graph_infonce.json")["cells"]
    joint = load("results/exp5_graph_retrieval/aggregate_graph_joint_005_graph_joint_010.json")["cells"]
    cells = {**base, **infonce, **joint}
    names = ["ID-only\nBCE", "Graph\nBCE", "Graph\npairwise", "Graph\nInfoNCE", "Joint\nλ=.05", "Joint\nλ=.10"]
    retrieval_names = ["Random\nbaseline", "Graph\nBCE", "Graph\npairwise", "Graph\nInfoNCE", "Joint\nλ=.05", "Joint\nλ=.10"]
    keys = [None, "graph_bce", "graph_pairwise", "graph_infonce", "graph_joint_005", "graph_joint_010"]
    definition = [exp2["definition_swap"]["roc_auc"]["mean"]] + [
        cells[key]["levels"]["definition_swap"]["roc_auc"]["mean"] for key in keys[1:]
    ]
    definition_std = [exp2["definition_swap"]["roc_auc"]["std"]] + [
        cells[key]["levels"]["definition_swap"]["roc_auc"]["std"] for key in keys[1:]
    ]
    mrr = [0.089] + [cells[key]["retrieval"]["mrr"]["mean"] for key in keys[1:]]
    hits1 = [0.020] + [cells[key]["retrieval"]["hits_at_1"]["mean"] for key in keys[1:]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(names))
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#8c564b", "#e377c2"]
    axes[0].bar(x, definition, yerr=definition_std, capsize=4, color=colors, alpha=0.88)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, names)
    axes[0].set_ylim(0.46, 0.56)
    axes[0].set_ylabel("Definition-swap ROC-AUC")
    axes[0].set_title("InfoNCE produces a small matching signal")
    axes[0].grid(axis="y", alpha=0.2)

    width = 0.36
    axes[1].bar(x - width / 2, mrr, width, label="MRR", color="#ff7f0e")
    axes[1].bar(x + width / 2, hits1, width, label="Hits@1", color="#17becf")
    axes[1].axhline(0.089, color="#ff7f0e", linestyle="--", linewidth=1, label="random MRR")
    axes[1].axhline(0.020, color="#17becf", linestyle=":", linewidth=1, label="random Hits@1")
    axes[1].set_xticks(x, retrieval_names)
    axes[1].set_ylim(0, 0.125)
    axes[1].set_ylabel("50-way retrieval")
    axes[1].set_title("Retrieval remains close to random")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Experiment 5: pure InfoNCE yields the only matching signal", fontsize=14)
    fig.tight_layout()
    output = Path("results/exp5_graph_retrieval/graph_retrieval_summary.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

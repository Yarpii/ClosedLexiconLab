"""Visualize the inductive context-encoder ablation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    exp2 = load("results/exp2_corruption_detection/exp2_aggregate.json")["aggregate"]
    exp3 = load("results/exp3_known_word_consistency/aggregate.json")
    exp4 = load("results/exp4_context_encoder/aggregate.json")
    labels = ["ID-only\ninductive", "Character", "Context +\ncharacter", "Character\ncosine", "Context + char\ncosine", "Known-word\nceiling"]
    definition = [
        exp2["definition_swap"]["roc_auc"]["mean"],
        exp4["cells"]["char_only"]["levels"]["definition_swap"]["roc_auc"]["mean"],
        exp4["cells"]["context_char"]["levels"]["definition_swap"]["roc_auc"]["mean"],
        exp4["cells"]["char_cosine"]["levels"]["definition_swap"]["roc_auc"]["mean"],
        exp4["cells"]["context_char_cosine"]["levels"]["definition_swap"]["roc_auc"]["mean"],
        exp3["known_word_levels"]["definition_swap"]["roc_auc"]["mean"],
    ]
    definition_std = [
        exp2["definition_swap"]["roc_auc"]["std"],
        *[exp4["cells"][cell]["levels"]["definition_swap"]["roc_auc"]["std"] for cell in ("char_only", "context_char", "char_cosine", "context_char_cosine")],
        exp3["known_word_levels"]["definition_swap"]["roc_auc"]["std"],
    ]
    pooled = [
        exp2["pooled_all_levels"]["roc_auc"]["mean"],
        *[exp4["cells"][cell]["levels"]["pooled_all_levels"]["roc_auc"]["mean"] for cell in ("char_only", "context_char", "char_cosine", "context_char_cosine")],
        exp3["known_word_levels"]["pooled_all_levels"]["roc_auc"]["mean"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(labels))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#d62728"]
    axes[0].bar(x, definition, yerr=definition_std, capsize=4, color=colors, alpha=0.88)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0.43, 0.97)
    axes[0].set_ylabel("Definition-swap ROC-AUC")
    axes[0].set_title("Flat context does not bridge the inductive gap")
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].bar(x, pooled, color=colors, alpha=0.88)
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.5, 0.94)
    axes[1].set_ylabel("Pooled ROC-AUC")
    axes[1].set_title("Other corruptions remain learnable")
    axes[1].grid(axis="y", alpha=0.2)

    fig.suptitle("Experiment 4: preserving relation structure matters", fontsize=14)
    fig.tight_layout()
    output = Path("results/exp4_context_encoder/context_encoder_summary.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Plot the known-word ceiling against corrected inductive Experiment 2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RESULTS = Path("results/exp3_known_word_consistency")
LEVELS = ("single_swap", "multi_swap", "neighbor_swap", "definition_swap", "structural_hard")
LABELS = ("Single", "Multi", "Neighbor", "Definition", "Structural")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    exp2 = load(Path("results/exp2_corruption_detection/exp2_aggregate.json"))["aggregate"]
    exp3 = load(RESULTS / "aggregate.json")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.45, 1, 1.3]})

    x = np.arange(len(LEVELS))
    inductive = [exp2[level]["roc_auc"]["mean"] for level in LEVELS]
    inductive_std = [exp2[level]["roc_auc"]["std"] for level in LEVELS]
    known = [exp3["known_word_levels"][level]["roc_auc"]["mean"] for level in LEVELS]
    known_std = [exp3["known_word_levels"][level]["roc_auc"]["std"] for level in LEVELS]
    axes[0].bar(x - 0.18, inductive, 0.36, yerr=inductive_std, capsize=3, label="Unseen target words")
    axes[0].bar(x + 0.18, known, 0.36, yerr=known_std, capsize=3, label="Known target words")
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, LABELS, rotation=25, ha="right")
    axes[0].set_ylim(0.4, 1.01)
    axes[0].set_ylabel("ROC-AUC (mean ± std)")
    axes[0].set_title("Same model, different information")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.2)

    buckets = list(exp3["inductive_exposure"])
    exposure = exp3["inductive_exposure"]
    bucket_auc = [exposure[b]["roc_auc"]["mean"] for b in buckets]
    bucket_std = [exposure[b]["roc_auc"]["std"] for b in buckets]
    bars = axes[1].bar(buckets, bucket_auc, yerr=bucket_std, capsize=4, color="#2ca02c", alpha=0.85)
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylim(0.4, 0.66)
    axes[1].set_xlabel("Target mentions in train definitions")
    axes[1].set_ylabel("Definition-swap ROC-AUC")
    axes[1].set_title("More context, better transfer")
    axes[1].grid(axis="y", alpha=0.2)
    for bar, b in zip(bars, buckets):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, 0.405,
            f"n≈{exposure[b]['mean_n_words']:.0f}", ha="center", va="bottom", fontsize=8,
        )

    for seed in exp3["seeds"]:
        run = load(RESULTS / f"exp3_seed{seed}.json")
        history = run["known_word_training"]["history"]
        axes[2].plot(
            [point["epoch"] for point in history],
            [point["val_roc_auc"] for point in history],
            label=f"seed {seed}", linewidth=1.8,
        )
    axes[2].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Validation ROC-AUC")
    axes[2].set_title("Known-word learning curves")
    axes[2].legend()
    axes[2].grid(alpha=0.2)

    fig.suptitle("Information availability—not encoder size—is the main bottleneck", fontsize=14)
    fig.tight_layout()
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "known_vs_inductive.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Create visual diagnostics for the Experiment 2 encoder ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CELL_LABELS = {
    "a0_mean_b0_bce": "Mean + BCE",
    "a0_mean_b1_pairwise": "Mean + pairwise",
    "a1_bigru_b0_bce": "BiGRU + BCE",
    "a1_bigru_b1_pairwise": "BiGRU + pairwise",
}
LEVEL_LABELS = {
    "single_swap": "Single",
    "multi_swap": "Multi",
    "neighbor_swap": "Neighbor",
    "definition_swap": "Definition",
    "structural_hard": "Structural",
    "pooled_all_levels": "Pooled",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_summary(aggregate_path: Path, output_path: Path) -> None:
    aggregate = _load(aggregate_path)
    cells = list(aggregate["cells"])
    levels = list(LEVEL_LABELS)
    colors = plt.get_cmap("tab10").colors[: len(cells)]

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [2.2, 1, 1]}
    )
    x = np.arange(len(levels))
    width = 0.19
    for index, (cell, color) in enumerate(zip(cells, colors)):
        row = aggregate["cells"][cell]
        means = [row["levels"][level]["roc_auc"]["mean"] for level in levels]
        stds = [row["levels"][level]["roc_auc"]["std"] for level in levels]
        axes[0].bar(
            x + (index - 1.5) * width, means, width, yerr=stds, capsize=2,
            color=color, label=CELL_LABELS.get(cell, cell), alpha=0.9,
        )

    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1, label="Chance (0.5)")
    axes[0].axvspan(2.5, 3.5, color="#d62728", alpha=0.08)
    axes[0].set_xticks(x, [LEVEL_LABELS[level] for level in levels], rotation=25, ha="right")
    axes[0].set_ylim(0.35, 0.95)
    axes[0].set_ylabel("ROC-AUC (mean ± std)")
    axes[0].set_title("Performance by corruption type")
    axes[0].legend(fontsize=8, ncols=2, loc="upper right")
    axes[0].grid(axis="y", alpha=0.2)

    other_levels = [level for level in levels[:5] if level != "definition_swap"]
    gaps, shortcuts = [], []
    for cell in cells:
        row = aggregate["cells"][cell]
        definition = row["levels"]["definition_swap"]["roc_auc"]["mean"]
        other_mean = np.mean([row["levels"][level]["roc_auc"]["mean"] for level in other_levels])
        gaps.append(definition - other_mean)
        shortcuts.append(row["paired_delta_detector_preference_auc"]["mean"])

    labels = [CELL_LABELS.get(cell, cell) for cell in cells]
    y = np.arange(len(cells))
    axes[1].barh(y, gaps, color="#d62728", alpha=0.85)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_yticks(y, labels, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Definition minus other tasks")
    axes[1].set_title("Definition performance gap")
    axes[1].grid(axis="x", alpha=0.2)

    axes[2].barh(y, shortcuts, color=colors, alpha=0.9)
    axes[2].axvline(0.5, color="black", linestyle="--", linewidth=1)
    axes[2].set_yticks(y, labels, fontsize=8)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0.5, 1.02)
    axes[2].set_xlabel("Shortcut ROC-AUC")
    axes[2].set_title("Shortcut predicts preference")
    axes[2].grid(axis="x", alpha=0.2)

    fig.suptitle("Corrected encoder/objective ablation: definition matching stays at chance", fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(results_dir: Path, output_path: Path) -> None:
    files = sorted(results_dir.glob("*/seed*.json"))
    if not files:
        raise FileNotFoundError(f"no seeded result files found below {results_dir}")

    runs = []
    for path in files:
        run = _load(path)
        training = run.get("training", {})
        history = training.get("history")
        is_tail = history is None
        if history is None:
            history = training.get("history_tail", [])
        if not history:
            continue
        runs.append((run, history, is_tail))

    used_tail = any(item[2] for item in runs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=used_tail, sharey=True)
    for axis, cell in zip(axes.flat, CELL_LABELS):
        cell_runs = [item for item in runs if item[0]["cell"]["name"] == cell]
        for run, history, _ in cell_runs:
            absolute_epochs = [point["epoch"] for point in history]
            epochs = list(range(1 - len(history), 1)) if used_tail else absolute_epochs
            stop_epoch = absolute_epochs[-1]
            axis.plot(
                epochs, [point["val_roc_auc"] for point in history], marker="o",
                markersize=3, linewidth=1.8,
                label=f"seed {run['seed']} (stop {stop_epoch})",
            )
        axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
        axis.set_title(CELL_LABELS[cell])
        axis.set_ylabel("Validation ROC-AUC")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Epochs before stop" if used_tail else "Epoch")

    if used_tail:
        note = "Last 5 saved validation points, aligned to each run's stopping epoch (0)"
    else:
        note = "Full validation histories"
    fig.suptitle(f"Training stability by model\n{note}", fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("results/exp2_corruption_detection/encoder_ablation"),
    )
    args = parser.parse_args()
    plot_summary(args.results_dir / "aggregate.json", args.results_dir / "ablation_summary.png")
    plot_training_curves(args.results_dir, args.results_dir / "training_curves.png")


if __name__ == "__main__":
    main()

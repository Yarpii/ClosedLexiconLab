"""Reproducibility and training-loop scaffolding shared across experiments."""
from __future__ import annotations

import json
import logging
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """CPU always works; CUDA is used automatically when available."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def git_commit_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("could not determine git commit hash: %s", e)
    return None


def run_metadata(seed: int, config: dict) -> dict:
    return {
        "seed": seed,
        "config": config,
        "git_commit": git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


class EarlyStopping:
    """Stops training when a validation metric hasn't improved for `patience` checks.
    Assumes higher is better (e.g. ROC-AUC, MRR); negate the metric if lower is better.
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: float | None = None
        self.n_bad_checks = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        """Returns True if this is the best score seen so far (caller should checkpoint)."""
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.n_bad_checks = 0
            return True
        self.n_bad_checks += 1
        if self.n_bad_checks >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(model: torch.nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model: torch.nn.Module, path: str | Path, device: torch.device) -> None:
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)


def save_json_result(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    logger.info("wrote results to %s", path)


@dataclass
class SeedResult:
    seed: int
    metrics: dict[str, float]


def aggregate_seed_results(results: list[SeedResult]) -> dict[str, dict[str, float]]:
    """mean/std across seeds for every metric key present in all results."""
    if not results:
        return {}
    keys = results[0].metrics.keys()
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        values = [r.metrics[k] for r in results if k in r.metrics]
        arr = np.asarray(values, dtype=float)
        agg[k] = {"mean": float(np.nanmean(arr)), "std": float(np.nanstd(arr)), "n_seeds": len(values)}
    return agg

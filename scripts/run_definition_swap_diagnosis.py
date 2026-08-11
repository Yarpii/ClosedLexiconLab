"""Run the read-only definition-swap diagnosis (no model retraining)."""
from __future__ import annotations

import argparse
import logging

from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import run
from training.config import load_config
from training.utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp2_corruption_detection/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    config.setdefault("diagnostics", {})["results_dir"] = config.get(
        "diagnostics", {}
    ).get("results_dir", "results/exp2_corruption_detection/diagnostics")
    run(config, args.seeds or config["seeds"], get_device())


if __name__ == "__main__":
    main()

"""Run the full pipeline in order: graph stats -> Experiment 1 -> Experiment 2 ->
generalization tests. Each stage uses its own config.yaml; pass --seeds to override
every stage's seed list at once.

Usage: python scripts/run_all.py [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    import scripts.build_graph as build_graph_mod

    build_graph_mod.main()

    seed_args = ["--seeds"] + [str(s) for s in args.seeds] if args.seeds else []

    from experiments.exp1_link_prediction.run import main as exp1_main
    from experiments.exp2_corruption_detection.run import main as exp2_main
    from experiments.generalization.run import main as gen_main

    sys.argv = ["run_exp1"] + seed_args
    logger.info("=== Experiment 1: link prediction ===")
    exp1_main()

    sys.argv = ["run_exp2"] + seed_args
    logger.info("=== Experiment 2: corruption detection ===")
    exp2_main()

    sys.argv = ["run_generalization"] + seed_args
    logger.info("=== generalization tests ===")
    gen_main()

    logger.info("all done.")


if __name__ == "__main__":
    main()

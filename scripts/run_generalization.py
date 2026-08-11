"""CLI entrypoint: python scripts/run_generalization.py [--config path] [--seeds 0 1 2]

Requires experiments/exp1_link_prediction/run.py to have already been run for the same
seeds (splits/checkpoints are reused, not retrained).
"""
from experiments.generalization.run import main

if __name__ == "__main__":
    main()

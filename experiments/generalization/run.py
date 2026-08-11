"""Entrypoint for generalization tests, per PLAN.md / README "generalization" section:

1. Held-out edges: already reported per-seed, per-level in results/exp1_link_prediction
   (standard test split) -- not recomputed here, just referenced in the final summary.
2. Held-out nodes (inductive split): experiments/generalization/inductive.py
3. Hard-negative-only evaluation: already broken out per-level within Experiment 1's
   results (hard_structural, lexical) -- referenced here, not recomputed.
4. Degree-bucket evaluation: experiments/generalization/degree_bucket.py, reusing
   Experiment 1's trained checkpoint + split for the same seed.
5. Shuffled-label / randomized-graph sanity check: experiments/generalization/randomized_graph.py,
   reusing graph/null_models.py's degree-preserving configuration model.

Requires Experiment 1 to have already been run for the same seeds (its splits and
checkpoints are reused for steps 1, 3, and 4) -- fails loudly if they're missing rather
than silently retraining a different model under the same name.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from data.adapter import load_default_lexicon
from graph.build import build_graph
from training.config import load_config
from training.negatives import NegativeSampler
from training.splits import (
    inductive_node_split_with_context,
    load_edge_split,
)
from training.utils import get_device, run_metadata, save_json_result, set_seed

from experiments.generalization.degree_bucket import run_degree_bucket_eval
from experiments.generalization.inductive import run_inductive_test
from experiments.generalization.randomized_graph import run_randomized_graph_trial

logger = logging.getLogger(__name__)


def _require_exp1_artifact(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Experiment 1 artifact: {path}. Run experiments/exp1_link_prediction/run.py "
            "for this seed first -- generalization tests reuse its splits/checkpoints rather than "
            "silently retraining a separate model under the same conditions."
        )


def run_one_seed(g, config: dict, seed: int, device: torch.device) -> dict:
    set_seed(seed)
    out: dict = {"seed": seed}

    # --- 2. inductive (held-out node) test ---
    ind_cfg = config["inductive"]
    ind_split = inductive_node_split_with_context(
        g, seed=seed, held_out_frac=ind_cfg["held_out_frac"], context_frac=ind_cfg["context_frac"]
    )
    ind_train_sampler = NegativeSampler(g, ind_split.graph_edges, g.edges, seed=seed)
    ind_eval_sampler = NegativeSampler(
        g, ind_split.graph_edges, g.edges, seed=seed + 1_000_000
    )
    ind_ckpt = Path(config["paths"]["checkpoints_dir"]) / f"inductive_seed{seed}.pt"
    out["inductive"] = run_inductive_test(
        g, ind_split, ind_train_sampler, ind_eval_sampler, device,
        tuple(ind_cfg["train_levels"]), tuple(ind_cfg["eval_levels"]), ind_cfg["eval_pool_size"],
        config["gnn"], str(ind_ckpt),
    )

    # --- 4. degree-bucket eval, reusing Experiment 1's split + checkpoint ---
    exp1_split_path = Path(config["paths"]["exp1_splits_dir"]) / f"exp1_seed{seed}.json"
    exp1_ckpt_path = Path(config["paths"]["exp1_checkpoints_dir"]) / f"gnn_seed{seed}.pt"
    _require_exp1_artifact(exp1_split_path)
    _require_exp1_artifact(exp1_ckpt_path)
    exp1_split = load_edge_split(g, exp1_split_path)
    db_cfg = config["degree_bucket"]
    db_sampler = NegativeSampler(g, exp1_split.train_edges, g.edges, seed=seed)
    out["degree_bucket"] = run_degree_bucket_eval(
        g, exp1_split, db_sampler, str(exp1_ckpt_path), config["gnn"],
        ("easy", "degree_aware", "hard_structural"), db_cfg["eval_pool_size"], db_cfg["n_buckets"], device,
    )

    # --- 5. randomized-graph sanity check ---
    rg_cfg = config["randomized_graph"]
    rg_trials = []
    for trial_idx in range(rg_cfg["n_trials"]):
        trial_seed = seed * 1000 + trial_idx
        ckpt = Path(config["paths"]["checkpoints_dir"]) / f"randomized_seed{seed}_trial{trial_idx}.pt"
        rg_trials.append(
            run_randomized_graph_trial(
                g, trial_seed, rg_cfg["split"], tuple(rg_cfg["train_levels"]), tuple(rg_cfg["eval_levels"]),
                rg_cfg["eval_pool_size"], config["gnn"], str(ckpt), device,
            )
        )
    out["randomized_graph_trials"] = rg_trials

    # --- 1 & 3: reference Experiment 1's per-level results (not recomputed) ---
    exp1_result_path = Path(config["paths"]["exp1_results_dir"]) / f"exp1_seed{seed}.json"
    _require_exp1_artifact(exp1_result_path)
    exp1_result = json.loads(exp1_result_path.read_text(encoding="utf-8"))
    out["held_out_edges_reference"] = exp1_result["results"]["directed_gnn"]
    out["hard_negative_only_reference"] = {
        level: exp1_result["results"]["directed_gnn"][level]
        for level in ("hard_structural", "lexical")
        if level in exp1_result["results"]["directed_gnn"]
    }

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/generalization/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    seeds = args.seeds or config["seeds"]
    device = get_device()
    logger.info("using device: %s", device)

    g = build_graph(load_default_lexicon())
    logger.info("graph: %d nodes, %d edges", g.n_nodes, g.n_edges)

    for seed in seeds:
        logger.info("=== generalization seed %d ===", seed)
        out = run_one_seed(g, config, seed, device)
        meta = run_metadata(seed, config)
        save_json_result({**meta, **out}, Path(config["paths"]["results_dir"]) / f"generalization_seed{seed}.json")

    logger.info("done. wrote generalization results to %s", config["paths"]["results_dir"])


if __name__ == "__main__":
    main()

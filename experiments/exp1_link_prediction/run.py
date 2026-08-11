"""Entrypoint for Experiment 1: edge reconstruction / link prediction.

Usage: python -m experiments.exp1_link_prediction.run [--config path] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from data.adapter import load_default_lexicon
from graph.build import build_graph
from models.baselines import (
    DegreePopularityBaseline,
    DirectedCommonNeighborBaseline,
    RandomBaseline,
)
from models.embeddings import NodeEmbeddingScorer
from models.gnn import (
    DirectedGraphSAGELinkPredictor,
    compute_structural_features,
    edges_to_index_tensors,
)
from training.config import load_config
from training.link_prediction_eval import evaluate_link_prediction
from training.negatives import NegativeSampler
from training.splits import save_edge_split, split_edges
from training.train_loops import train_link_predictor
from training.utils import (
    aggregate_seed_results,
    get_device,
    load_checkpoint,
    run_metadata,
    save_json_result,
    set_seed,
    SeedResult,
)

import networkx as nx

logger = logging.getLogger(__name__)


def _nx_train_graph(n_nodes: int, train_edges) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(train_edges)
    return G


def run_one_seed(g, config: dict, seed: int, device: torch.device) -> dict:
    set_seed(seed)
    split_cfg = config["split"]
    split = split_edges(g, seed=seed, train_frac=split_cfg["train_frac"], val_frac=split_cfg["val_frac"])
    splits_dir = Path(config["paths"]["splits_dir"])
    save_edge_split(g, split, splits_dir / f"exp1_seed{seed}.json")

    neg_cfg = config["negatives"]
    train_levels = tuple(neg_cfg["train_levels"])
    eval_levels = tuple(neg_cfg["eval_levels"])
    pool_size = neg_cfg["eval_pool_size"]

    # NegativeSampler is stateful. Give every training run its own stream and
    # recreate the same evaluation stream for every model. Reusing one sampler
    # made examples depend on which models happened to run first.
    def training_sampler() -> NegativeSampler:
        return NegativeSampler(g, split.train_edges, g.edges, seed=seed)

    def evaluation_sampler() -> NegativeSampler:
        return NegativeSampler(g, split.train_edges, g.edges, seed=seed + 1_000_000)

    results: dict[str, dict] = {}
    param_counts: dict[str, int] = {}

    # --- non-neural baselines ---
    for baseline_cls in (RandomBaseline, DegreePopularityBaseline, DirectedCommonNeighborBaseline):
        baseline = baseline_cls(seed=seed) if baseline_cls is RandomBaseline else baseline_cls()
        baseline.fit(g.n_nodes, split.train_edges)
        score_fn = lambda pairs, b=baseline: b.score_batch(pairs)
        results[baseline.name] = evaluate_link_prediction(
            score_fn, split.test_edges, evaluation_sampler(), eval_levels, pool_size
        )
        param_counts[baseline.name] = 0

    # --- learned embedding baseline (no message passing) ---
    emb_cfg = config["embedding_baseline"]
    embedding_model = NodeEmbeddingScorer(g.n_nodes, dim=emb_cfg["dim"])
    param_counts["embedding_dot_product"] = embedding_model.n_parameters()
    dummy_x = torch.zeros(g.n_nodes, 1)  # unused by this model's encode()
    train_src, train_dst = edges_to_index_tensors(split.train_edges)
    emb_ckpt = Path(config["paths"]["checkpoints_dir"]) / f"embedding_seed{seed}.pt"
    emb_train_info = train_link_predictor(
        embedding_model, dummy_x, train_src, train_dst, split.train_edges, split.val_edges,
        training_sampler(), g.n_nodes, device, train_levels,
        lr=emb_cfg["lr"], weight_decay=emb_cfg["weight_decay"],
        max_epochs=emb_cfg["max_epochs"], patience=emb_cfg["patience"], checkpoint_path=str(emb_ckpt),
    )
    load_checkpoint(embedding_model, emb_ckpt, device)
    embedding_model.eval()

    def embedding_score_fn(pairs, m=embedding_model):
        src = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        dst = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        with torch.no_grad():
            return m.score(src, dst).cpu().tolist()

    results["embedding_dot_product"] = evaluate_link_prediction(
        embedding_score_fn, split.test_edges, evaluation_sampler(), eval_levels, pool_size
    )
    results["embedding_dot_product"]["_training"] = emb_train_info

    # --- directed GNN ---
    gnn_cfg = config["gnn"]
    gnn_model = DirectedGraphSAGELinkPredictor(
        in_dim=2, hidden_dim=gnn_cfg["hidden_dim"], n_layers=gnn_cfg["n_layers"], dropout=gnn_cfg["dropout"]
    )
    param_counts["directed_gnn"] = gnn_model.n_parameters()
    G_train = _nx_train_graph(g.n_nodes, split.train_edges)
    x_struct = compute_structural_features(G_train, g.n_nodes)
    gnn_ckpt = Path(config["paths"]["checkpoints_dir"]) / f"gnn_seed{seed}.pt"
    gnn_train_info = train_link_predictor(
        gnn_model, x_struct, train_src, train_dst, split.train_edges, split.val_edges,
        training_sampler(), g.n_nodes, device, train_levels,
        lr=gnn_cfg["lr"], weight_decay=gnn_cfg["weight_decay"],
        max_epochs=gnn_cfg["max_epochs"], patience=gnn_cfg["patience"], checkpoint_path=str(gnn_ckpt),
    )
    load_checkpoint(gnn_model, gnn_ckpt, device)
    gnn_model.eval()
    with torch.no_grad():
        h_final = gnn_model.encode(x_struct.to(device), train_src.to(device), train_dst.to(device), g.n_nodes)

    def gnn_score_fn(pairs, m=gnn_model, h=h_final):
        src = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        dst = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        with torch.no_grad():
            return m.score_pairs(h, src, dst).cpu().tolist()

    results["directed_gnn"] = evaluate_link_prediction(
        gnn_score_fn, split.test_edges, evaluation_sampler(), eval_levels, pool_size
    )
    results["directed_gnn"]["_training"] = gnn_train_info

    return {"seed": seed, "results": results, "param_counts": param_counts, "n_test_edges": len(split.test_edges)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/exp1_link_prediction/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    config = load_config(args.config)
    seeds = args.seeds or config["seeds"]
    device = get_device()
    logger.info("using device: %s", device)

    g = build_graph(load_default_lexicon())
    logger.info("graph: %d nodes, %d edges", g.n_nodes, g.n_edges)

    per_seed_outputs = []
    for seed in seeds:
        logger.info("=== seed %d ===", seed)
        out = run_one_seed(g, config, seed, device)
        per_seed_outputs.append(out)
        meta = run_metadata(seed, config)
        save_json_result(
            {**meta, **out}, Path(config["paths"]["results_dir"]) / f"exp1_seed{seed}.json"
        )

    # aggregate ROC-AUC/PR-AUC/MRR/Hits@10 per model per level across seeds
    aggregate: dict[str, dict[str, dict]] = {}
    model_names = per_seed_outputs[0]["results"].keys()
    for model_name in model_names:
        level_names = [
            lv for lv in per_seed_outputs[0]["results"][model_name].keys() if lv != "_training"
        ]
        aggregate[model_name] = {}
        for level in level_names:
            seed_results = []
            for out in per_seed_outputs:
                entry = out["results"][model_name][level]
                if entry["classification"] is None:
                    continue
                metrics = dict(entry["classification"])
                if entry["ranking"] is not None:
                    metrics.update({f"rank_{k}": v for k, v in entry["ranking"].items()})
                seed_results.append(SeedResult(seed=out["seed"], metrics=metrics))
            aggregate[model_name][level] = aggregate_seed_results(seed_results)

    save_json_result(
        {"seeds": seeds, "aggregate": aggregate, "git_commit": run_metadata(seeds[0], config)["git_commit"]},
        Path(config["paths"]["results_dir"]) / "exp1_aggregate.json",
    )
    logger.info("done. wrote aggregate results to %s", config["paths"]["results_dir"])


if __name__ == "__main__":
    main()

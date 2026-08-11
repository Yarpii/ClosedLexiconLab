"""Degree-bucket evaluation: does the trained Experiment-1 GNN perform differently on
low-degree vs high-degree words? Reuses Experiment 1's saved split + checkpoint for the
given seed rather than retraining, per the project's "reuse existing artifacts" note.
"""
from __future__ import annotations

import networkx as nx
import torch

from graph.build import LexiconGraph
from models.gnn import DirectedGraphSAGELinkPredictor, compute_structural_features, edges_to_index_tensors
from training.link_prediction_eval import evaluate_link_prediction
from training.negatives import NegativeSampler
from training.splits import EdgeSplit
from training.utils import load_checkpoint


def bucket_edges_by_source_degree(
    g: LexiconGraph, train_edges: tuple[tuple[int, int], ...], test_edges: tuple[tuple[int, int], ...], n_buckets: int
) -> dict[str, list[tuple[int, int]]]:
    """Buckets computed on TRAIN-graph degree of the edge's source node (the word
    being defined) -- never on full-graph degree, so bucket assignment for a test
    edge doesn't leak test-graph structure.
    """
    G = nx.DiGraph()
    G.add_nodes_from(range(g.n_nodes))
    G.add_edges_from(train_edges)
    degree = {n: G.in_degree(n) + G.out_degree(n) for n in G.nodes}

    sorted_degrees = sorted(degree.values())
    cut_points = [sorted_degrees[int(len(sorted_degrees) * i / n_buckets)] for i in range(1, n_buckets)]

    def bucket_of(d: int) -> int:
        for i, cp in enumerate(cut_points):
            if d <= cp:
                return i
        return n_buckets - 1

    buckets: dict[str, list[tuple[int, int]]] = {f"bucket_{i}": [] for i in range(n_buckets)}
    for u, v in test_edges:
        b = bucket_of(degree.get(u, 0))
        buckets[f"bucket_{b}"].append((u, v))
    return buckets


def run_degree_bucket_eval(
    g: LexiconGraph,
    split: EdgeSplit,
    sampler: NegativeSampler,
    checkpoint_path: str,
    gnn_cfg: dict,
    eval_levels: tuple[str, ...],
    pool_size: int,
    n_buckets: int,
    device: torch.device,
) -> dict:
    model = DirectedGraphSAGELinkPredictor(
        in_dim=2, hidden_dim=gnn_cfg["hidden_dim"], n_layers=gnn_cfg["n_layers"], dropout=gnn_cfg["dropout"]
    ).to(device)
    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    G_train = nx.DiGraph()
    G_train.add_nodes_from(range(g.n_nodes))
    G_train.add_edges_from(split.train_edges)
    x = compute_structural_features(G_train, g.n_nodes).to(device)
    src, dst = edges_to_index_tensors(split.train_edges, device=device)
    with torch.no_grad():
        h = model.encode(x, src, dst, g.n_nodes)

    def score_fn(pairs, m=model, h=h):
        s = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        d = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        with torch.no_grad():
            return m.score_pairs(h, s, d).cpu().tolist()

    buckets = bucket_edges_by_source_degree(g, split.train_edges, split.test_edges, n_buckets)
    results = {}
    for bucket_name, edges in buckets.items():
        if not edges:
            results[bucket_name] = {"n_edges": 0}
            continue
        level_results = evaluate_link_prediction(score_fn, tuple(edges), sampler, eval_levels, pool_size)
        results[bucket_name] = {"n_edges": len(edges), "levels": level_results}
    return results

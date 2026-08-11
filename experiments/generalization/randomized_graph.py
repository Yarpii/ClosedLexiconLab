"""Shuffled-label / randomized-graph sanity check.

Trains the exact same architecture and training procedure as Experiment 1's GNN, but
on a degree-preserving configuration-model reshuffling of the real graph (reusing
graph/null_models.py, the same null model used for the giant-SCC sanity check). If the
model's link-prediction performance on the randomized graph is close to its
performance on the real graph, that would indicate it's mostly exploiting degree/
density patterns rather than this graph's specific structure -- exactly the failure
mode the prior giant-SCC research warned about, now checked directly against the
learned model instead of only against SCC size.
"""
from __future__ import annotations

import networkx as nx
import torch

from graph.build import LexiconGraph
from graph.null_models import degree_preserving_configuration_model
from models.gnn import DirectedGraphSAGELinkPredictor, compute_structural_features, edges_to_index_tensors
from training.link_prediction_eval import evaluate_link_prediction
from training.negatives import NegativeSampler
from training.splits import split_edges
from training.train_loops import train_link_predictor


def run_randomized_graph_trial(
    g: LexiconGraph,
    trial_seed: int,
    split_cfg: dict,
    train_levels: tuple[str, ...],
    eval_levels: tuple[str, ...],
    pool_size: int,
    gnn_cfg: dict,
    checkpoint_path: str,
    device: torch.device,
) -> dict:
    G_random = degree_preserving_configuration_model(g, seed=trial_seed)
    random_edges = tuple(sorted(G_random.edges()))
    random_graph = LexiconGraph(words=g.words, word_to_idx=g.word_to_idx, edges=random_edges, entries=g.entries)

    split = split_edges(random_graph, seed=trial_seed, train_frac=split_cfg["train_frac"], val_frac=split_cfg["val_frac"])
    train_sampler = NegativeSampler(random_graph, split.train_edges, random_graph.edges, seed=trial_seed)

    model = DirectedGraphSAGELinkPredictor(
        in_dim=2, hidden_dim=gnn_cfg["hidden_dim"], n_layers=gnn_cfg["n_layers"], dropout=gnn_cfg["dropout"]
    )
    G_train = nx.DiGraph()
    G_train.add_nodes_from(range(random_graph.n_nodes))
    G_train.add_edges_from(split.train_edges)
    x = compute_structural_features(G_train, random_graph.n_nodes)
    train_src, train_dst = edges_to_index_tensors(split.train_edges)

    train_info = train_link_predictor(
        model, x, train_src, train_dst, split.train_edges, split.val_edges,
        train_sampler, random_graph.n_nodes, device,
        train_levels, lr=gnn_cfg["lr"], weight_decay=gnn_cfg["weight_decay"],
        max_epochs=gnn_cfg["max_epochs"], patience=gnn_cfg["patience"], checkpoint_path=checkpoint_path,
    )
    from training.utils import load_checkpoint

    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    with torch.no_grad():
        h = model.encode(x.to(device), train_src.to(device), train_dst.to(device), random_graph.n_nodes)

    def score_fn(pairs, m=model, h=h):
        s = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        d = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        with torch.no_grad():
            return m.score_pairs(h, s, d).cpu().tolist()

    eval_sampler = NegativeSampler(
        random_graph, split.train_edges, random_graph.edges, seed=trial_seed + 1_000_000
    )
    results = evaluate_link_prediction(
        score_fn, split.test_edges, eval_sampler, eval_levels, pool_size
    )
    return {"trial_seed": trial_seed, "training": train_info, "results": results, "n_random_edges": len(random_edges)}

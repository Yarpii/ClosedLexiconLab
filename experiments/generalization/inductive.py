"""Inductive (held-out-node) link prediction test.

Trains the same DirectedGraphSAGELinkPredictor architecture as Experiment 1, but the
training loss only ever sees edges among train nodes (loss_train_edges); held-out
nodes contribute only "context" edges to the message-passing graph (see
training/splits.InductiveContextSplit). At evaluation, probe edges -- entirely unseen
in any form during training -- are scored using embeddings computed by the *same*
frozen aggregation weights over the *same* graph_edges. Because node input features
are purely structural (no per-node ID embedding table), this is a meaningful test of
whether the learned aggregation function generalizes to nodes it never trained on,
not just whether a lookup table has a row for them.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn

from graph.build import LexiconGraph
from models.gnn import DirectedGraphSAGELinkPredictor, compute_structural_features, edges_to_index_tensors
from training.link_prediction_eval import evaluate_link_prediction
from training.metrics import binary_classification_metrics
from training.negatives import NegativeSampler
from training.splits import InductiveContextSplit
from training.utils import EarlyStopping, save_checkpoint

logger = logging.getLogger(__name__)


def _nx_graph(n_nodes: int, edges):
    import networkx as nx

    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(edges)
    return G


def run_inductive_test(
    g: LexiconGraph,
    split: InductiveContextSplit,
    train_sampler: NegativeSampler,
    eval_sampler: NegativeSampler,
    device: torch.device,
    train_levels: tuple[str, ...],
    eval_levels: tuple[str, ...],
    pool_size: int,
    gnn_cfg: dict,
    checkpoint_path: str,
) -> dict:
    model = DirectedGraphSAGELinkPredictor(
        in_dim=2, hidden_dim=gnn_cfg["hidden_dim"], n_layers=gnn_cfg["n_layers"], dropout=gnn_cfg["dropout"]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=gnn_cfg["lr"], weight_decay=gnn_cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(patience=gnn_cfg["patience"])

    # Message-passing graph: train edges + held-out nodes' *context* edges only.
    G_ctx = _nx_graph(g.n_nodes, split.graph_edges)
    x = compute_structural_features(G_ctx, g.n_nodes).to(device)
    ctx_src, ctx_dst = edges_to_index_tensors(split.graph_edges, device=device)

    def build_pairs(positives, levels):
        pairs, labels = [(u, v) for u, v in positives], [1] * len(positives)
        for level in levels:
            for u, v in positives:
                neg = train_sampler.sample(u, v, level)
                if neg is not None:
                    pairs.append((u, neg))
                    labels.append(0)
        return pairs, labels

    # A small held-out slice of loss_train_edges doubles as the validation set for
    # early stopping (probe_edges are reserved for final evaluation only).
    n_val = max(1, len(split.loss_train_edges) // 10)
    val_edges = split.loss_train_edges[:n_val]
    train_edges = split.loss_train_edges[n_val:]

    val_pairs, val_labels = build_pairs(val_edges, train_levels)
    val_src = torch.tensor([p[0] for p in val_pairs], dtype=torch.long, device=device)
    val_dst = torch.tensor([p[1] for p in val_pairs], dtype=torch.long, device=device)
    val_labels_t = torch.tensor(val_labels, dtype=torch.float32, device=device)

    for epoch in range(gnn_cfg["max_epochs"]):
        model.train()
        tr_pairs, tr_labels = build_pairs(train_edges, train_levels)
        tr_src = torch.tensor([p[0] for p in tr_pairs], dtype=torch.long, device=device)
        tr_dst = torch.tensor([p[1] for p in tr_pairs], dtype=torch.long, device=device)
        tr_labels_t = torch.tensor(tr_labels, dtype=torch.float32, device=device)

        optimizer.zero_grad()
        h = model.encode(x, ctx_src, ctx_dst, g.n_nodes)
        scores = model.score_pairs(h, tr_src, tr_dst)
        loss = loss_fn(scores, tr_labels_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            h_eval = model.encode(x, ctx_src, ctx_dst, g.n_nodes)
            val_scores = model.score_pairs(h_eval, val_src, val_dst)
            val_metrics = binary_classification_metrics(val_scores.cpu().numpy(), val_labels_t.cpu().numpy().astype(int))
        is_best = stopper.step(val_metrics.roc_auc)
        if is_best:
            save_checkpoint(model, checkpoint_path)
        if stopper.should_stop:
            logger.info("inductive test: early stopping at epoch %d", epoch)
            break

    from training.utils import load_checkpoint

    load_checkpoint(model, checkpoint_path, device)
    model.eval()
    with torch.no_grad():
        h_final = model.encode(x, ctx_src, ctx_dst, g.n_nodes)

    def score_fn(pairs, m=model, h=h_final):
        src = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        dst = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        with torch.no_grad():
            return m.score_pairs(h, src, dst).cpu().tolist()

    probe_results = evaluate_link_prediction(
        score_fn, split.probe_edges, eval_sampler, eval_levels, pool_size
    )
    return {
        "n_held_out_nodes": len(split.held_out_nodes),
        "n_context_edges": len(split.graph_edges) - len(split.loss_train_edges),
        "n_probe_edges": len(split.probe_edges),
        "probe_results": probe_results,
        "best_val_roc_auc": stopper.best_score,
    }

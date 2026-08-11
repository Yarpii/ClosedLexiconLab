"""Learned node embeddings + directed dot-product scoring: a simple neural baseline,
distinct from the message-passing GNN in models/gnn.py. Trained per-node lookup table
(transductive only -- unlike the GNN, this cannot score nodes absent from training,
which is itself part of the inductive-generalization comparison in the README).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NodeEmbeddingScorer(nn.Module):
    def __init__(self, n_nodes: int, dim: int = 32):
        super().__init__()
        self.src_embedding = nn.Embedding(n_nodes, dim)
        self.dst_embedding = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.src_embedding.weight, std=0.1)
        nn.init.normal_(self.dst_embedding.weight, std=0.1)

    def score(self, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        h_src = self.src_embedding(src_idx)
        h_dst = self.dst_embedding(dst_idx)
        return (h_src * h_dst).sum(dim=-1)

    # encode/score_pairs mirror models.gnn.DirectedGraphSAGELinkPredictor's interface
    # so both models can share one training loop (training/train_loops.py). This model
    # ignores the graph structure entirely -- "encoding" is just a lookup table.
    def encode(self, x, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> None:
        return None

    def score_pairs(self, h, pair_src: torch.Tensor, pair_dst: torch.Tensor) -> torch.Tensor:
        return self.score(pair_src, pair_dst)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

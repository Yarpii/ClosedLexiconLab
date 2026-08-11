"""Small, hand-rolled directed message-passing network for link prediction.

Why not PyTorch Geometric: the graph is tiny (2707 nodes, ~11-12k edges). A directed
mean-aggregation layer is ~30 lines of scatter-add and is easy to audit end-to-end;
pulling in PyG adds a large dependency with its own build/version surface for no
architectural benefit at this scale. PyG would earn its place for a bigger graph or an
architecture needing its optimized attention/sparse kernels -- neither applies here.

Directed handling: in- and out-neighborhoods are aggregated *separately* (not
symmetrized into an undirected graph), and the final edge scorer applies distinct
learned projections to the "source role" and "target role" of a node's embedding, so
score(u, v) != score(v, u) in general.

Node input features are purely structural (log in/out-degree on whatever graph
snapshot is visible at the time -- no per-node ID embedding table). This is what makes
the model usable, unmodified, for the inductive generalization test in
experiments/generalization: a node's representation is computed by the shared
aggregation function from its (possibly newly revealed) neighborhood, not looked up
from a table that only has rows for nodes seen during training.
"""
from __future__ import annotations

import networkx as nx
import torch
import torch.nn as nn


def compute_structural_features(G: nx.DiGraph, n_nodes: int) -> torch.Tensor:
    out_deg = torch.zeros(n_nodes)
    in_deg = torch.zeros(n_nodes)
    for n in G.nodes:
        out_deg[n] = G.out_degree(n)
        in_deg[n] = G.in_degree(n)
    return torch.stack([torch.log1p(out_deg), torch.log1p(in_deg)], dim=1)


def edges_to_index_tensors(edges: tuple[tuple[int, int], ...], device=None) -> tuple[torch.Tensor, torch.Tensor]:
    if not edges:
        z = torch.zeros(0, dtype=torch.long, device=device)
        return z, z
    src = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device)
    dst = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device)
    return src, dst


def _scatter_mean(messages: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros(dim_size, messages.size(1), device=messages.device, dtype=messages.dtype)
    if index.numel() == 0:
        return out
    out.index_add_(0, index, messages)
    count = torch.zeros(dim_size, device=messages.device, dtype=messages.dtype)
    count.index_add_(0, index, torch.ones_like(index, dtype=messages.dtype))
    count = count.clamp(min=1.0).unsqueeze(1)
    return out / count


class DirectedSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.out_nbr_lin = nn.Linear(in_dim, out_dim)
        self.in_nbr_lin = nn.Linear(in_dim, out_dim)
        self.combine = nn.Linear(out_dim * 3, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        # out-neighbor aggregation at u: mean over x[v] for edges (u -> v)
        out_agg = _scatter_mean(x[dst], src, n_nodes)
        # in-neighbor aggregation at u: mean over x[v] for edges (v -> u)
        in_agg = _scatter_mean(x[src], dst, n_nodes)
        combined = torch.cat([self.self_lin(x), self.out_nbr_lin(out_agg), self.in_nbr_lin(in_agg)], dim=1)
        return self.dropout(self.act(self.combine(combined)))


class DirectedDotScorer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.src_proj = nn.Linear(dim, dim)
        self.dst_proj = nn.Linear(dim, dim)

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        return (self.src_proj(h_src) * self.dst_proj(h_dst)).sum(dim=-1)


class DirectedGraphSAGELinkPredictor(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 32, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * n_layers
        self.layers = nn.ModuleList(
            [DirectedSAGELayer(dims[i], dims[i + 1], dropout=dropout) for i in range(n_layers)]
        )
        self.scorer = DirectedDotScorer(hidden_dim)

    def encode(self, x: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, src, dst, n_nodes)
        return h

    def score_pairs(self, h: torch.Tensor, pair_src: torch.Tensor, pair_dst: torch.Tensor) -> torch.Tensor:
        return self.scorer(h[pair_src], h[pair_dst])

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

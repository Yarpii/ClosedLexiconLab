"""Non-neural link prediction baselines, all fit/computed on the train graph only.

Directed-graph note: several standard link-prediction heuristics (common neighbors,
Adamic-Adar, ...) are defined for undirected graphs. The common-neighbor baseline here
is an explicit directed adaptation: it counts length-2 directed paths u -> x -> v
(x in successors(u) and x in predecessors(v)), rather than symmetrizing the graph.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod

import networkx as nx


class LinkPredictionBaseline(ABC):
    name: str

    @abstractmethod
    def fit(self, n_nodes: int, train_edges: tuple[tuple[int, int], ...]) -> None:
        raise NotImplementedError

    @abstractmethod
    def score(self, u: int, v: int) -> float:
        raise NotImplementedError

    def score_batch(self, pairs: list[tuple[int, int]]) -> list[float]:
        return [self.score(u, v) for u, v in pairs]


class RandomBaseline(LinkPredictionBaseline):
    name = "random"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def fit(self, n_nodes, train_edges) -> None:
        pass

    def score(self, u: int, v: int) -> float:
        return self.rng.random()


class DegreePopularityBaseline(LinkPredictionBaseline):
    """score(u, v) = out-degree(u) * in-degree(v) on the train graph: pure popularity,
    no notion of which specific pair is plausible. A model beating this is doing more
    than exploiting frequency.
    """

    name = "degree_popularity"

    def fit(self, n_nodes, train_edges) -> None:
        G = nx.DiGraph()
        G.add_nodes_from(range(n_nodes))
        G.add_edges_from(train_edges)
        self.out_deg = dict(G.out_degree())
        self.in_deg = dict(G.in_degree())

    def score(self, u: int, v: int) -> float:
        return float(self.out_deg.get(u, 0) * self.in_deg.get(v, 0))


class DirectedCommonNeighborBaseline(LinkPredictionBaseline):
    """score(u, v) = |successors(u) ∩ predecessors(v)|: number of length-2 directed
    paths u -> x -> v on the train graph.
    """

    name = "directed_common_neighbor"

    def fit(self, n_nodes, train_edges) -> None:
        G = nx.DiGraph()
        G.add_nodes_from(range(n_nodes))
        G.add_edges_from(train_edges)
        self.G = G
        self.successors = {n: set(G.successors(n)) for n in G.nodes}
        self.predecessors = {n: set(G.predecessors(n)) for n in G.nodes}

    def score(self, u: int, v: int) -> float:
        return float(len(self.successors.get(u, set()) & self.predecessors.get(v, set())))


class EmbeddingDotProductBaseline(LinkPredictionBaseline):
    """Simple learned node embeddings (no message passing) + directed dot-product
    scoring. Trained separately via training/embedding_trainer.py; this class just
    wraps the resulting lookup table so it can be evaluated through the same interface
    as the other baselines.
    """

    name = "embedding_dot_product"

    def __init__(self, src_embeddings, dst_embeddings):
        self.src_embeddings = src_embeddings  # numpy array [n_nodes, dim]
        self.dst_embeddings = dst_embeddings

    def fit(self, n_nodes, train_edges) -> None:
        pass  # embeddings are trained externally and passed in at construction time

    def score(self, u: int, v: int) -> float:
        return float((self.src_embeddings[u] * self.dst_embeddings[v]).sum())

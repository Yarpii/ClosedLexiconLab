"""Graph statistics: degree distributions and SCC structure.

These are descriptive/sanity-check tools, not evidence of semantics (see PLAN.md and
README "What this does and doesn't show" -- prior research on this project already
established that giant-SCC size alone is a density artifact, reproduced fresh in
graph/null_models.py against this exact graph rather than assumed from an older run).
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from graph.build import LexiconGraph


def to_networkx(g: LexiconGraph) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(range(g.n_nodes))
    G.add_edges_from(g.edges)
    return G


@dataclass(frozen=True)
class GraphStats:
    n_nodes: int
    n_edges: int
    mean_out_degree: float
    mean_in_degree: float
    n_sccs: int
    giant_scc_size: int
    giant_scc_fraction: float
    n_isolated_nodes: int


def compute_stats(g: LexiconGraph) -> GraphStats:
    G = to_networkx(g)
    sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
    giant = len(sccs[0]) if sccs else 0
    isolated = sum(1 for n in G.nodes if G.in_degree(n) == 0 and G.out_degree(n) == 0)
    return GraphStats(
        n_nodes=g.n_nodes,
        n_edges=g.n_edges,
        mean_out_degree=g.n_edges / g.n_nodes,
        mean_in_degree=g.n_edges / g.n_nodes,
        n_sccs=len(sccs),
        giant_scc_size=giant,
        giant_scc_fraction=giant / g.n_nodes,
        n_isolated_nodes=isolated,
    )


def top_in_degree(g: LexiconGraph, k: int = 20) -> list[tuple[str, int]]:
    G = to_networkx(g)
    ranked = sorted(G.in_degree, key=lambda x: -x[1])[:k]
    return [(g.words[idx], d) for idx, d in ranked]

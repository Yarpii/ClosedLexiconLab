"""Null models for the "is giant-SCC size just a density artifact?" sanity check.

Reuses the approach from prior research on this project (Erdos-Renyi and a
degree-preserving configuration model), but recomputes it fresh against this exact
graph rather than assuming the previously reported percentages still hold -- this
graph's edge/node counts differ somewhat from the earlier run (see README), so the
comparison is only meaningful if both the real graph and the null models are measured
consistently, here, now.

This module is deliberately kept as a *sanity baseline*: it is also reused directly by
the generalization "shuffled-label / randomized-graph" test in experiments/generalization,
per PLAN.md, instead of re-implementing degree-preserving shuffling twice.
"""
from __future__ import annotations

import random

import networkx as nx

from graph.build import LexiconGraph


def erdos_renyi_like(g: LexiconGraph, seed: int) -> nx.DiGraph:
    """Directed Erdos-Renyi graph with the same n and (approximately) the same m."""
    rng = random.Random(seed)
    n, m = g.n_nodes, g.n_edges
    G = nx.gnm_random_graph(n, m, seed=rng.randint(0, 2**31 - 1), directed=True)
    return G


def degree_preserving_configuration_model(g: LexiconGraph, seed: int) -> nx.DiGraph:
    """Directed configuration model: exact in/out-degree sequence preserved, edges reshuffled."""
    G_real = nx.DiGraph()
    G_real.add_nodes_from(range(g.n_nodes))
    G_real.add_edges_from(g.edges)
    in_deg = [d for _, d in sorted(G_real.in_degree(), key=lambda x: x[0])]
    out_deg = [d for _, d in sorted(G_real.out_degree(), key=lambda x: x[0])]

    G = nx.directed_configuration_model(out_deg, in_deg, seed=seed)
    G = nx.DiGraph(G)  # collapse multi-edges/self-loops introduced by the stub-matching model
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def giant_scc_fraction(G: nx.DiGraph, n_nodes: int) -> float:
    sccs = list(nx.strongly_connected_components(G))
    if not sccs:
        return 0.0
    return max(len(c) for c in sccs) / n_nodes


def run_null_model_comparison(g: LexiconGraph, seed: int = 0, n_trials: int = 5) -> dict:
    """Compare giant-SCC fraction of the real graph vs both null models, averaged over trials."""
    G_real = nx.DiGraph()
    G_real.add_nodes_from(range(g.n_nodes))
    G_real.add_edges_from(g.edges)
    real_frac = giant_scc_fraction(G_real, g.n_nodes)

    er_fracs, config_fracs = [], []
    for trial in range(n_trials):
        trial_seed = seed + trial
        er_fracs.append(giant_scc_fraction(erdos_renyi_like(g, trial_seed), g.n_nodes))
        config_fracs.append(
            giant_scc_fraction(degree_preserving_configuration_model(g, trial_seed), g.n_nodes)
        )

    def mean_std(xs: list[float]) -> tuple[float, float]:
        m = sum(xs) / len(xs)
        var = sum((x - m) ** 2 for x in xs) / len(xs)
        return m, var**0.5

    er_mean, er_std = mean_std(er_fracs)
    cfg_mean, cfg_std = mean_std(config_fracs)
    return {
        "real_giant_scc_fraction": real_frac,
        "erdos_renyi_giant_scc_fraction_mean": er_mean,
        "erdos_renyi_giant_scc_fraction_std": er_std,
        "config_model_giant_scc_fraction_mean": cfg_mean,
        "config_model_giant_scc_fraction_std": cfg_std,
        "n_trials": n_trials,
    }

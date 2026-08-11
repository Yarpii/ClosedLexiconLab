"""Build the definition graph, print/save descriptive stats, and run the null-model
sanity check (Erdos-Renyi + degree-preserving configuration model vs. giant-SCC size).

Usage: python scripts/build_graph.py
"""
from __future__ import annotations

import logging
from pathlib import Path

from data.adapter import load_default_lexicon
from graph.build import build_graph
from graph.null_models import run_null_model_comparison
from graph.stats import compute_stats, top_in_degree
from training.utils import save_json_result

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    entries = load_default_lexicon()
    g = build_graph(entries)
    stats = compute_stats(g)
    logger.info("graph stats: %s", stats)

    top20 = top_in_degree(g, k=20)
    logger.info("top in-degree words: %s", top20)

    null_model_results = run_null_model_comparison(g, seed=0, n_trials=5)
    logger.info("null model comparison: %s", null_model_results)

    payload = {
        "n_nodes": stats.n_nodes,
        "n_edges": stats.n_edges,
        "mean_out_degree": stats.mean_out_degree,
        "mean_in_degree": stats.mean_in_degree,
        "n_sccs": stats.n_sccs,
        "giant_scc_size": stats.giant_scc_size,
        "giant_scc_fraction": stats.giant_scc_fraction,
        "n_isolated_nodes": stats.n_isolated_nodes,
        "top_in_degree_words": top20,
        "null_model_comparison": null_model_results,
    }
    save_json_result(payload, Path("results") / "graph_stats.json")


if __name__ == "__main__":
    main()

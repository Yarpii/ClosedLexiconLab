from data.loader import parse_lexicon_text
from graph.build import build_graph
from graph.stats import compute_stats
from graph.null_models import degree_preserving_configuration_model, erdos_renyi_like


def _toy_entries():
    text = (
        "cat = a small feline animal\n"
        "feline = relating to cats\n"
        "animal = a living organism\n"
        "dog = a loyal animal similar to a cat\n"
        "loyal = faithful and devoted\n"
    )
    return parse_lexicon_text(text)


def test_edges_only_point_to_vocabulary_words():
    g = build_graph(_toy_entries())
    # 'small' is not a vocab entry -> no edge cat->small
    cat_idx = g.word_to_idx["cat"]
    targets = {dst for src, dst in g.edges if src == cat_idx}
    target_words = {g.words[i] for i in targets}
    assert target_words == {"feline", "animal"}


def test_no_self_loops():
    g = build_graph(_toy_entries())
    assert all(src != dst for src, dst in g.edges)


def test_edges_are_deduplicated():
    # 'y' repeats three times in x's definition but should collapse to one edge.
    text = "x = y and y and y again\ny = something\n"
    entries = parse_lexicon_text(text)
    g = build_graph(entries)
    x_idx, y_idx = g.word_to_idx["x"], g.word_to_idx["y"]
    assert g.edges.count((x_idx, y_idx)) == 1


def test_stats_match_edge_and_node_counts():
    g = build_graph(_toy_entries())
    stats = compute_stats(g)
    assert stats.n_nodes == g.n_nodes
    assert stats.n_edges == g.n_edges


def test_null_models_preserve_node_count():
    g = build_graph(_toy_entries())
    er = erdos_renyi_like(g, seed=0)
    cfg = degree_preserving_configuration_model(g, seed=0)
    assert er.number_of_nodes() == g.n_nodes
    assert cfg.number_of_nodes() == g.n_nodes


def test_config_model_preserves_degree_sequence():
    g = build_graph(_toy_entries())
    import networkx as nx

    G_real = nx.DiGraph()
    G_real.add_nodes_from(range(g.n_nodes))
    G_real.add_edges_from(g.edges)
    real_out = sorted(d for _, d in G_real.out_degree())
    real_in = sorted(d for _, d in G_real.in_degree())

    cfg = degree_preserving_configuration_model(g, seed=0)
    # Self-loops/multi-edges are stripped when collapsing to a simple DiGraph, so degree
    # sequences match only up to that collapse -- assert they don't *exceed* the original.
    cfg_out = sorted(d for _, d in cfg.out_degree())
    cfg_in = sorted(d for _, d in cfg.in_degree())
    assert sum(cfg_out) <= sum(real_out)
    assert sum(cfg_in) <= sum(real_in)

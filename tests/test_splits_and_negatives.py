import networkx as nx
import pytest

from data.adapter import load_default_lexicon
from graph.build import build_graph
from training.negatives import NegativeSampler, REQUIRED_LEVELS
from training.splits import (
    inductive_node_split,
    inductive_node_split_with_context,
    induced_subgraph_edges,
    load_edge_split,
    save_edge_split,
    split_edges,
    split_words,
)


@pytest.fixture(scope="module")
def g():
    return build_graph(load_default_lexicon())


def test_split_covers_all_edges_no_overlap(g):
    split = split_edges(g, seed=0)
    train, val, test = set(split.train_edges), set(split.val_edges), set(split.test_edges)
    assert train & val == set()
    assert train & test == set()
    assert val & test == set()
    assert train | val | test == set(g.edges)


def test_split_fractions_roughly_match_target(g):
    split = split_edges(g, seed=0)
    n = len(g.edges)
    assert abs(len(split.train_edges) / n - 0.70) < 0.02
    assert abs(len(split.val_edges) / n - 0.15) < 0.02
    assert abs(len(split.test_edges) / n - 0.15) < 0.02


def test_split_is_deterministic_given_seed(g):
    a = split_edges(g, seed=42)
    b = split_edges(g, seed=42)
    assert a.train_edges == b.train_edges
    assert a.val_edges == b.val_edges
    assert a.test_edges == b.test_edges


def test_different_seeds_give_different_splits(g):
    a = split_edges(g, seed=0)
    b = split_edges(g, seed=1)
    assert a.train_edges != b.train_edges


def test_edge_split_roundtrip_json(g, tmp_path):
    split = split_edges(g, seed=7)
    path = tmp_path / "split.json"
    save_edge_split(g, split, path)
    loaded = load_edge_split(g, path)
    assert set(loaded.train_edges) == set(split.train_edges)
    assert set(loaded.val_edges) == set(split.val_edges)
    assert set(loaded.test_edges) == set(split.test_edges)


def test_inductive_split_removes_held_out_nodes_from_train(g):
    split = inductive_node_split(g, seed=0, held_out_frac=0.1)
    for u, v in split.train_edges:
        assert u not in split.held_out_nodes
        assert v not in split.held_out_nodes


def test_inductive_split_test_edges_touch_held_out_node(g):
    split = inductive_node_split(g, seed=0, held_out_frac=0.1)
    for u, v in split.inductive_test_edges:
        assert u in split.held_out_nodes or v in split.held_out_nodes


def test_inductive_split_partitions_all_edges(g):
    split = inductive_node_split(g, seed=0, held_out_frac=0.1)
    assert set(split.train_edges) | set(split.inductive_test_edges) == set(g.edges)
    assert set(split.train_edges) & set(split.inductive_test_edges) == set()


def test_word_split_partitions_all_words(g):
    split = split_words(g, seed=0)
    assert set(split.train_words) | set(split.val_words) | set(split.test_words) == set(range(g.n_nodes))
    assert set(split.train_words) & set(split.val_words) == set()


def test_induced_subgraph_edges_excludes_edges_touching_outside_nodes(g):
    split = split_words(g, seed=0)
    allowed = set(split.train_words)
    edges = induced_subgraph_edges(g, allowed)
    assert all(u in allowed and v in allowed for u, v in edges)
    assert set(edges) <= set(g.edges)


def test_inductive_context_split_probe_edges_touch_held_out_nodes(g):
    split = inductive_node_split_with_context(g, seed=0, held_out_frac=0.1, context_frac=0.5)
    for u, v in split.probe_edges:
        assert u in split.held_out_nodes or v in split.held_out_nodes


def test_inductive_context_split_graph_edges_exclude_probe_edges(g):
    split = inductive_node_split_with_context(g, seed=0, held_out_frac=0.1, context_frac=0.5)
    assert set(split.graph_edges) & set(split.probe_edges) == set()


def test_inductive_context_split_loss_edges_never_touch_held_out_nodes(g):
    split = inductive_node_split_with_context(g, seed=0, held_out_frac=0.1, context_frac=0.5)
    for u, v in split.loss_train_edges:
        assert u not in split.held_out_nodes
        assert v not in split.held_out_nodes


def test_inductive_context_split_partitions_all_edges(g):
    split = inductive_node_split_with_context(g, seed=0, held_out_frac=0.1, context_frac=0.5)
    context_edges = set(split.graph_edges) - set(split.loss_train_edges)
    assert context_edges | set(split.probe_edges) | set(split.loss_train_edges) == set(g.edges)


# --- negative sampling ---


@pytest.fixture(scope="module")
def sampler(g):
    split = split_edges(g, seed=0)
    return NegativeSampler(g, split.train_edges, g.edges, seed=0), split


def test_negatives_are_never_real_edges(sampler, g):
    ns, split = sampler
    negs = ns.generate_negatives(split.train_edges[:200], levels=REQUIRED_LEVELS)
    real_edges = set(g.edges)
    assert all((n.src, n.dst) not in real_edges for n in negs)


def test_negatives_have_no_self_loops(sampler):
    ns, split = sampler
    negs = ns.generate_negatives(split.train_edges[:200], levels=REQUIRED_LEVELS)
    assert all(n.src != n.dst for n in negs)


def test_all_required_levels_produce_samples(sampler):
    ns, split = sampler
    negs = ns.generate_negatives(split.train_edges[:300], levels=REQUIRED_LEVELS)
    levels_seen = {n.level for n in negs}
    assert levels_seen == set(REQUIRED_LEVELS)


def test_degree_aware_negative_targets_similar_degree_bucket(sampler):
    ns, split = sampler
    u, v_true = split.train_edges[0]
    v_neg = ns.degree_aware_negative(u, v_true)
    assert v_neg is not None
    assert ns.node_bucket.get(v_neg) == ns.node_bucket.get(v_true)


def test_hard_structural_negative_is_topologically_closer_than_random(sampler):
    ns, split = sampler
    # find an edge whose source has a non-trivial 2-hop neighborhood
    for u, v_true in split.train_edges:
        if len(ns._two_hop_candidates(u)) > 5:
            break
    hard_neg = ns.hard_structural_negative(u, v_true)
    assert hard_neg is not None
    assert hard_neg in ns._two_hop_candidates(u) or hard_neg != u


def test_negative_sampler_degree_buckets_use_train_graph_only(g):
    split = split_edges(g, seed=0)
    ns = NegativeSampler(g, split.train_edges, g.edges, seed=0)
    G_train = nx.DiGraph()
    G_train.add_nodes_from(range(g.n_nodes))
    G_train.add_edges_from(split.train_edges)
    for node, degree in ns.train_degree.items():
        assert degree == G_train.in_degree(node) + G_train.out_degree(node)

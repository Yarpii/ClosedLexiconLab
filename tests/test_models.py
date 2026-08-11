import networkx as nx
import torch

from models.baselines import (
    DegreePopularityBaseline,
    DirectedCommonNeighborBaseline,
    RandomBaseline,
)
from models.embeddings import NodeEmbeddingScorer
from models.gnn import (
    DirectedGraphSAGELinkPredictor,
    compute_structural_features,
    edges_to_index_tensors,
)


def _toy_graph():
    edges = [(0, 1), (1, 2), (0, 2), (2, 3)]
    G = nx.DiGraph()
    G.add_nodes_from(range(4))
    G.add_edges_from(edges)
    return G, tuple(edges)


def test_random_baseline_scores_in_unit_interval():
    b = RandomBaseline(seed=0)
    b.fit(4, ())
    for _ in range(10):
        assert 0.0 <= b.score(0, 1) <= 1.0


def test_degree_baseline_prefers_high_degree_targets():
    G, edges = _toy_graph()
    b = DegreePopularityBaseline()
    b.fit(4, edges)
    # node 2 has higher in-degree than node 1
    assert b.score(0, 2) > b.score(3, 1)


def test_directed_common_neighbor_counts_length_two_paths():
    G, edges = _toy_graph()
    b = DirectedCommonNeighborBaseline()
    b.fit(4, edges)
    # 0 -> 1 -> 2 and 0 -> 2 directly: common neighbor score(0,2) counts x in succ(0) & pred(2)
    # succ(0) = {1,2}, pred(2) = {1,0} -> intersection {1} -> score 1
    assert b.score(0, 2) == 1.0
    assert b.score(3, 0) == 0.0  # no path


def test_node_embedding_scorer_directional_asymmetry():
    torch.manual_seed(0)
    model = NodeEmbeddingScorer(n_nodes=5, dim=4)
    s1 = model.score(torch.tensor([0]), torch.tensor([1])).item()
    s2 = model.score(torch.tensor([1]), torch.tensor([0])).item()
    assert s1 != s2  # separate src/dst tables -> not symmetric in general


def test_gnn_forward_pass_shapes():
    G, edges = _toy_graph()
    n = 4
    x = compute_structural_features(G, n)
    assert x.shape == (4, 2)
    src, dst = edges_to_index_tensors(edges)
    model = DirectedGraphSAGELinkPredictor(in_dim=2, hidden_dim=8, n_layers=2)
    h = model.encode(x, src, dst, n)
    assert h.shape == (4, 8)
    scores = model.score_pairs(h, src, dst)
    assert scores.shape == (4,)


def test_gnn_scores_are_directionally_asymmetric():
    G, edges = _toy_graph()
    n = 4
    x = compute_structural_features(G, n)
    src, dst = edges_to_index_tensors(edges)
    torch.manual_seed(0)
    model = DirectedGraphSAGELinkPredictor(in_dim=2, hidden_dim=8, n_layers=1)
    h = model.encode(x, src, dst, n)
    s_uv = model.score_pairs(h, torch.tensor([0]), torch.tensor([1])).item()
    s_vu = model.score_pairs(h, torch.tensor([1]), torch.tensor([0])).item()
    assert s_uv != s_vu


def test_gnn_handles_empty_edge_set_without_crashing():
    n = 4
    x = torch.zeros(n, 2)
    src, dst = edges_to_index_tensors(())
    model = DirectedGraphSAGELinkPredictor(in_dim=2, hidden_dim=8, n_layers=2)
    h = model.encode(x, src, dst, n)
    assert h.shape == (4, 8)


def test_gnn_param_count_is_reported():
    model = DirectedGraphSAGELinkPredictor(in_dim=2, hidden_dim=8, n_layers=2)
    assert model.n_parameters() > 0

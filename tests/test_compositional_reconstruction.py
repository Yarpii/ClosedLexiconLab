import torch

from experiments.exp14_compositional_reconstruction.run import ranking_metrics


def test_ranking_metrics_identify_diagonal_targets():
    result=ranking_metrics(torch.eye(3),torch.arange(3))
    assert result["mrr"] == 1.0
    assert result["hits_at_1"] == 1.0
    assert result["median_rank"] == 1.0


def test_ranking_metrics_use_explicit_candidate_targets():
    scores=torch.tensor([[0.,2.,1.],[3.,0.,1.]])
    result=ranking_metrics(scores,torch.tensor([1,2]))
    assert result["ranks"] == [1.0,2.0]
    assert result["mrr"] == 0.75

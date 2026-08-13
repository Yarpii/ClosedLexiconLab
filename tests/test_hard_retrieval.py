import pytest
import torch

from experiments.exp6_hard_retrieval.run import graph_hard_mask, weighted_infonce


def test_graph_hard_mask_is_symmetric_and_excludes_diagonal():
    mask=graph_hard_mask((3,7,9),((3,7),(9,3),(1,3)))
    assert mask.tolist()==[[False,True,True],[True,False,False],[True,False,False]]


def test_weighted_infonce_penalizes_hard_negative_more():
    logits=torch.tensor([[2.0,1.0],[1.0,2.0]])
    mask=torch.tensor([[False,True],[True,False]])
    assert weighted_infonce(logits,mask,2.0)>weighted_infonce(logits,mask,1.0)
    with pytest.raises(ValueError): weighted_infonce(logits,mask,0.5)

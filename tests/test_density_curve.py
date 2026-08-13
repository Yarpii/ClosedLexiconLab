import pytest

from experiments.exp7_density_curve.run import context_coverage, nested_train_subset


def test_nested_train_subsets_are_monotonic_prefixes():
    words=tuple(range(100))
    subsets=[nested_train_subset(words,f) for f in (.25,.5,.75,1.0)]
    assert [len(s) for s in subsets]==[25,50,75,100]
    assert all(subsets[i+1][:len(subsets[i])]==subsets[i] for i in range(3))


def test_nested_subset_rejects_invalid_fraction():
    with pytest.raises(ValueError): nested_train_subset((1,2,3),0)


def test_context_coverage_counts_only_target_incoming_edges():
    result=context_coverage(((1,4),(2,4),(4,8),(1,9)),(4,8,7))
    assert result["n_zero_context"]==1
    assert result["mean_incoming_references"]==1.0

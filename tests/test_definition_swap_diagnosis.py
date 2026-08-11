import numpy as np

from experiments.exp2_corruption_detection.diagnostics.definition_swap_diagnosis import (
    compute_centroid,
    correlation_pair,
    paired_summary,
)


def test_centroid_uses_supplied_vectors_only():
    train = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(compute_centroid(train), [2.0, 3.0])


def test_centroid_rejects_empty_input():
    try:
        compute_centroid(np.empty((0, 2)))
    except ValueError:
        pass
    else:
        raise AssertionError("empty input should fail")


def test_paired_summary_uses_borrowed_minus_own_direction():
    result = paired_summary(np.asarray([1.0, 2.0]), np.asarray([3.0, 6.0]))
    assert result["borrowed_minus_own"]["mean"] == 3.0


def test_correlations_report_linear_and_rank_relationships():
    x = np.arange(10, dtype=float)
    result = correlation_pair(x, x * 2.0)
    assert np.isclose(result["pearson_r"], 1.0)
    assert np.isclose(result["spearman_r"], 1.0)
    assert result["pearson_p"] < 1e-6


def test_constant_correlation_is_explicitly_undefined():
    result = correlation_pair(np.ones(5), np.arange(5))
    assert result["pearson_r"] is None
    assert result["spearman_r"] is None

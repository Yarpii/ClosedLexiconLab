import pytest

from experiments.exp3_known_word_consistency.run import exposure_bucket


@pytest.mark.parametrize(
    ("count", "expected"),
    [(0, "0"), (1, "1"), (2, "2-5"), (5, "2-5"), (6, "6+"), (100, "6+")],
)
def test_exposure_bucket_boundaries(count, expected):
    assert exposure_bucket(count) == expected


def test_exposure_bucket_rejects_negative_counts():
    with pytest.raises(ValueError, match="negative"):
        exposure_bucket(-1)

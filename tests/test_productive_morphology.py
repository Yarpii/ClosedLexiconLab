import torch

from experiments.exp10_productive_morphology.audit import (
    apply_affix, build_nonce_cases, move_affix, shuffled_characters,
)


def test_affix_position_controls_preserve_character_multiset():
    for affix, position in (("un", "prefix"), ("less", "suffix")):
        canonical = apply_affix("dax", affix, position)
        moved = move_affix("dax", affix, position)
        assert sorted(canonical) == sorted(moved)
        assert canonical != moved


def test_shuffle_is_deterministic_and_preserves_characters():
    first = shuffled_characters("daxless", 123)
    assert first == shuffled_characters("daxless", 123)
    assert first != "daxless"
    assert sorted(first) == sorted("daxless")


def test_nonce_cases_are_balanced():
    cases = build_nonce_cases(["dax", "pem"], 0)
    assert len(cases) == 10
    assert torch.bincount(torch.tensor([case["label"] for case in cases])).tolist() == [2] * 5

import torch

from experiments.exp12_order_contrast.run import counterfactual_spellings, retrieval_mrr


def test_counterfactual_spellings_are_matched_and_deterministic():
    words = ["careless", "unknown", "level"]
    shuffled, reversed_words = counterfactual_spellings(words, 4)
    assert (shuffled, reversed_words) == counterfactual_spellings(words, 4)
    for original, shuffled_word, reversed_word in zip(words, shuffled, reversed_words):
        assert sorted(original) == sorted(shuffled_word) == sorted(reversed_word)
        assert original != shuffled_word
        assert original != reversed_word


def test_retrieval_mrr_is_one_for_diagonal_maximum():
    assert retrieval_mrr(torch.eye(3)) == 1.0

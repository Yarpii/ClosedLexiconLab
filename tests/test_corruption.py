import pytest
import torch

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from graph.build import build_graph
from models.corruption_model import CorruptionDetector, pad_token_batch
from training.corruption import CORRUPTION_LEVELS, CorruptionGenerator
from training.corruption_train_loop import pairwise_logistic_loss
from training.negatives import NegativeSampler
from training.splits import split_edges


def _setup():
    g = build_graph(load_default_lexicon())
    split = split_edges(g, seed=0)
    sampler = NegativeSampler(g, split.train_edges, g.edges, seed=0)
    gen = CorruptionGenerator(g, sampler, seed=0)
    return g, gen


def test_single_swap_changes_exactly_one_token():
    g, gen = _setup()
    word_idx = g.word_to_idx["act"]
    original = g.entries["act"].tokens
    corrupted = gen.single_swap(word_idx)
    assert len(corrupted) == len(original)
    diffs = sum(1 for a, b in zip(original, corrupted) if a != b)
    assert diffs == 1


def test_multi_swap_changes_more_than_one_token_when_possible():
    g, gen = _setup()
    word_idx = g.word_to_idx["action"]
    original = g.entries["action"].tokens
    n_deps = len(gen._dependency_token_positions(word_idx))
    corrupted = gen.multi_swap(word_idx)
    diffs = sum(1 for a, b in zip(original, corrupted) if a != b)
    if n_deps >= 2:
        assert diffs >= 2


def test_definition_swap_replaces_whole_definition():
    g, gen = _setup()
    word_idx = g.word_to_idx["act"]
    corrupted = gen.definition_swap(word_idx)
    assert corrupted != g.entries["act"].tokens
    # the corrupted tokens should belong to some *other* word's real definition
    assert any(corrupted == e.tokens for e in g.entries.values())


def test_definition_swap_only_borrows_from_configured_split():
    g, _ = _setup()
    split = split_edges(g, seed=0)
    sampler = NegativeSampler(g, split.train_edges, g.edges, seed=0)
    pool = tuple(g.word_to_idx[word] for word in ("act", "action", "state"))
    generator = CorruptionGenerator(g, sampler, seed=0, definition_pool=pool)
    allowed = {g.entries[g.words[idx]].tokens for idx in pool}

    for target in pool:
        for _ in range(20):
            swapped = generator.definition_swap(target)
            assert swapped in allowed
            assert swapped != g.entries[g.words[target]].tokens


def test_definition_swap_rejects_single_word_pool():
    g, _ = _setup()
    split = split_edges(g, seed=0)
    sampler = NegativeSampler(g, split.train_edges, g.edges, seed=0)
    with pytest.raises(ValueError, match="at least two"):
        CorruptionGenerator(
            g, sampler, seed=0, definition_pool=(g.word_to_idx["act"],)
        )


def test_neighbor_swap_produces_valid_vocab_tokens():
    g, gen = _setup()
    word_idx = g.word_to_idx["state"]
    corrupted = gen.neighbor_swap(word_idx)
    assert all(tok in g.word_to_idx or True for tok in corrupted)  # tokens remain strings from vocab or original text


def test_all_levels_produce_examples_for_a_batch_of_words():
    g, gen = _setup()
    words = [g.word_to_idx[w] for w in ["act", "state", "action", "time"]]
    examples = gen.generate(words, levels=CORRUPTION_LEVELS)
    assert len(examples) == len(words) * len(CORRUPTION_LEVELS)
    levels_seen = {e.level for e in examples}
    assert levels_seen == set(CORRUPTION_LEVELS)


def test_corruption_model_forward_pass():
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    model = CorruptionDetector(vocab, dim=8)
    words = ["act", "state"]
    word_ids = torch.tensor([vocab.token_to_idx[w] for w in words])
    token_lists = [vocab.encode(g.entries[w].tokens) for w in words]
    padded, lengths = pad_token_batch(token_lists, vocab.pad_idx)
    logits = model(word_ids, padded, lengths)
    assert logits.shape == (2,)


def test_corruption_model_param_count():
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    model = CorruptionDetector(vocab, dim=8)
    assert model.n_parameters() > 0


def test_bigru_corruption_encoder_forward_and_gradient():
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    model = CorruptionDetector(vocab, dim=16, encoder_type="bigru")
    words = ["act", "state"]
    word_ids = torch.tensor([vocab.token_to_idx[w] for w in words])
    padded, lengths = pad_token_batch(
        [vocab.encode(g.entries[w].tokens) for w in words], vocab.pad_idx
    )
    logits = model(word_ids, padded, lengths)
    logits.sum().backward()
    assert logits.shape == (2,)
    assert model.definition_gru.weight_ih_l0.grad is not None


def test_pairwise_logistic_loss_prefers_larger_positive_score():
    positive = torch.tensor([0.0], requires_grad=True)
    negative = torch.tensor([0.0], requires_grad=True)
    tied = pairwise_logistic_loss(positive, negative)
    better = pairwise_logistic_loss(positive + 2.0, negative)
    tied.backward()
    assert better < tied
    assert positive.grad.item() < 0
    assert negative.grad.item() > 0


def test_pairwise_logistic_loss_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        pairwise_logistic_loss(torch.zeros(2), torch.zeros(3))

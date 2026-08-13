import torch

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp4_context_encoder.context import build_incoming_contexts
from graph.build import build_graph
from models.corruption_model import ContextCorruptionDetector, pad_token_batch


def _data():
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    return g, vocab


def test_contexts_use_only_supplied_source_definitions_and_remove_target_token():
    g, vocab = _data()
    source = g.word_to_idx["ability"]
    target = g.word_to_idx["act"]
    contexts, metadata = build_incoming_contexts(g, vocab, (source,))
    target_vocab_id = vocab.token_to_idx[g.words[target]]
    decoded = [vocab.idx_to_token[idx] for idx in contexts[target_vocab_id]]

    assert "act" not in decoded
    assert set(decoded).issubset(set(g.entries["ability"].tokens) - {"act"})
    assert metadata["source_scope"] == "train definitions only"
    assert metadata["own_definition_excluded"] is True


def test_context_model_handles_context_and_zero_context_with_gradients():
    g, vocab = _data()
    contexts, _ = build_incoming_contexts(
        g, vocab, (g.word_to_idx["ability"],)
    )
    word_strings = {vocab.token_to_idx[word]: word for word in g.words}
    model = ContextCorruptionDetector(
        vocab, word_strings, contexts, dim=8, use_context=True
    )
    words = ["act", "absence"]
    word_ids = torch.tensor([vocab.token_to_idx[word] for word in words])
    padded, lengths = pad_token_batch(
        [vocab.encode(g.entries[word].tokens) for word in words], vocab.pad_idx
    )
    logits = model(word_ids, padded, lengths)
    logits.sum().backward()

    assert logits.shape == (2,)
    assert model.char_embedding.weight.grad is not None
    assert model.token_embedding.weight.grad is not None
    assert model.word_context_lengths[vocab.token_to_idx["absence"]] == 0


def test_char_only_target_encoder_does_not_require_contexts():
    g, vocab = _data()
    word_strings = {vocab.token_to_idx[word]: word for word in g.words}
    model = ContextCorruptionDetector(
        vocab, word_strings, {}, dim=8, use_context=False
    )
    word_ids = torch.tensor([vocab.token_to_idx["ability"]])
    padded, lengths = pad_token_batch(
        [vocab.encode(g.entries["ability"].tokens)], vocab.pad_idx
    )
    assert model(word_ids, padded, lengths).shape == (1,)


def test_cosine_head_forces_relational_score_and_trains_scale():
    g, vocab = _data()
    contexts, _ = build_incoming_contexts(g, vocab, (g.word_to_idx["ability"],))
    word_strings = {vocab.token_to_idx[word]: word for word in g.words}
    model = ContextCorruptionDetector(
        vocab, word_strings, contexts, dim=8, use_context=True,
        matching_head="cosine",
    )
    word_ids = torch.tensor([vocab.token_to_idx["act"]])
    padded, lengths = pad_token_batch(
        [vocab.encode(g.entries["act"].tokens)], vocab.pad_idx
    )
    score = model(word_ids, padded, lengths)
    score.sum().backward()

    assert score.shape == (1,)
    assert model.logit_scale.grad is not None
    assert all(parameter.grad is None for parameter in model.classifier.parameters())

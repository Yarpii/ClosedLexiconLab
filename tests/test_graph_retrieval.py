import torch

from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp5_graph_retrieval.run import retrieval_pair_accuracy, train_infonce, visible_reference_edges
from graph.build import build_graph
from models.corruption_model import GraphContextCorruptionDetector, pad_token_batch


def test_visible_edges_only_reveal_train_definition_sources():
    g = build_graph(load_default_lexicon())
    train = (g.word_to_idx["ability"], g.word_to_idx["able"])
    edges = visible_reference_edges(g, train)
    assert edges
    assert {src for src, _ in edges}.issubset(set(train))
    assert any(dst not in train for _, dst in edges)


def test_graph_context_model_scores_held_out_target_and_backpropagates():
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    train = (g.word_to_idx["ability"], g.word_to_idx["able"])
    visible = visible_reference_edges(g, train)
    word_strings = {vocab.token_to_idx[word]: word for word in g.words}
    graph_word_ids = [vocab.token_to_idx[word] for word in g.words]
    model = GraphContextCorruptionDetector(
        vocab, word_strings, graph_word_ids, visible, dim=8, n_layers=2,
        matching_head="cosine",
    )
    target = "act"
    word_ids = torch.tensor([vocab.token_to_idx[target]])
    padded, lengths = pad_token_batch(
        [vocab.encode(g.entries[target].tokens)], vocab.pad_idx
    )
    score = model(word_ids, padded, lengths)
    score.sum().backward()
    assert score.shape == (1,)
    assert model.graph_layers[0].in_nbr_lin.weight.grad is not None
    assert model.char_embedding.weight.grad is not None
    assert model.token_embedding.weight.grad is not None


def test_infonce_training_exports_retrieval_history(tmp_path):
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    words = tuple(range(8))
    visible = visible_reference_edges(g, words)
    model = GraphContextCorruptionDetector(
        vocab, {vocab.token_to_idx[word]: word for word in g.words},
        [vocab.token_to_idx[word] for word in g.words], visible,
        dim=8, n_layers=1, matching_head="cosine",
    )
    info = train_infonce(
        model, g, vocab, words[:6], words[6:], torch.device("cpu"),
        {"lr": 0.01, "weight_decay": 0.0, "max_epochs": 2, "patience": 2},
        tmp_path / "tiny.pt",
    )
    assert info["objective"] == "full_in_split_infonce"
    assert len(info["history"]) == 2
    assert "val_mrr" in info["history"][0]


def test_retrieval_pair_accuracy_has_chance_and_perfect_endpoints():
    tied = torch.zeros(3, 3)
    perfect = torch.eye(3)
    assert retrieval_pair_accuracy(tied) == 0.0
    assert retrieval_pair_accuracy(perfect) == 1.0

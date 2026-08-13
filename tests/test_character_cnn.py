import torch

from data.text_vocab import TextVocab
from models.corruption_model import CharacterCNNCorruptionDetector


def test_character_cnn_is_order_sensitive_and_boundary_aware():
    vocab = TextVocab({"<pad>": 0, "daxless": 1}, ("<pad>", "daxless"))
    model = CharacterCNNCorruptionDetector(vocab, {1: "daxless"}, dim=8, dropout=0.0)
    model.eval()
    with torch.no_grad():
        encoded = model.encode_character_strings(["daxless", "lessdax", "sselxad"], torch.device("cpu"))
    assert not torch.allclose(encoded[0], encoded[1])
    assert not torch.allclose(encoded[0], encoded[2])


def test_character_cnn_can_use_order_sensitive_definition_encoder():
    vocab = TextVocab({"<pad>":0,"a":1,"b":2,"dax":3},("<pad>","a","b","dax"))
    model = CharacterCNNCorruptionDetector(vocab,{3:"dax"},dim=8,dropout=0.0,definition_encoder_type="bigru")
    model.eval(); ids=torch.tensor([[1,2],[2,1]]); lengths=torch.tensor([2,2])
    with torch.no_grad(): encoded=model.encode_definition(ids,lengths)
    assert not torch.allclose(encoded[0],encoded[1])

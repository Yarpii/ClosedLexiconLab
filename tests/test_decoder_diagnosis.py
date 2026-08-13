import torch
from experiments.exp20_decoder_diagnosis.run import scheduled_loss
from experiments.exp17_definition_generation.run import DefinitionGenerator
from data.text_vocab import TextVocab

def test_scheduled_loss_is_finite():
    vocab=TextVocab({"<pad>":0,"dax":1,"meaning":2},("<pad>","dax","meaning")); model=DefinitionGenerator(vocab,{1:"dax"},8,0.); words=torch.tensor([1]); target=torch.tensor([[2,model.eos]])
    assert torch.isfinite(scheduled_loss(model,words,target,.5))

import torch
from data.adapter import load_default_lexicon
from data.text_vocab import build_text_vocab
from experiments.exp8_evidence_attention.evidence import build_definition_evidence
from graph.build import build_graph
from models.corruption_model import EvidenceAttentionCorruptionDetector,pad_token_batch

def _data():
    g=build_graph(load_default_lexicon()); vocab=build_text_vocab(list(g.entries.values())); return g,vocab

def test_evidence_keeps_definitions_separate_and_removes_target():
    g,vocab=_data(); sources=(g.word_to_idx["ability"],g.word_to_idx["able"])
    evidence,meta=build_definition_evidence(g,vocab,sources,max_evidence=8)
    target=vocab.token_to_idx["something"]; assert target in evidence; assert len(evidence[target])==2
    for definition in evidence[target]: assert "something" not in [vocab.idx_to_token[i] for i in definition]
    assert meta["source_scope"]=="train definitions only"

def test_attention_encoder_uses_evidence_and_zero_evidence_fallback():
    g,vocab=_data(); evidence,_=build_definition_evidence(g,vocab,(g.word_to_idx["ability"],))
    model=EvidenceAttentionCorruptionDetector(vocab,{vocab.token_to_idx[w]:w for w in g.words},evidence,dim=8,max_evidence=4,max_tokens=16,use_evidence=True)
    words=["act","absence"]; ids=torch.tensor([vocab.token_to_idx[w] for w in words]); padded,lengths=pad_token_batch([vocab.encode(g.entries[w].tokens) for w in words],vocab.pad_idx)
    scores=model(ids,padded,lengths); scores.sum().backward()
    assert scores.shape==(2,); assert model.query_proj.weight.grad is not None; assert model.token_embedding.weight.grad is not None
    assert model.evidence_mask[vocab.token_to_idx["act"]].any(); assert not model.evidence_mask[vocab.token_to_idx["absence"]].any()

def test_shuffled_character_assignment_can_preserve_word_inventory_without_identity():
    g,vocab=_data(); original={vocab.token_to_idx[w]:w for w in g.words}
    shifted=list(g.words[1:])+[g.words[0]]; shuffled={vocab.token_to_idx[w]:shifted[i] for i,w in enumerate(g.words)}
    assert set(original.values())==set(shuffled.values())
    assert all(original[key]!=shuffled[key] for key in original)

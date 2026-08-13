"""Build separate, auditable evidence definitions from train sources only."""
from __future__ import annotations
from data.text_vocab import TextVocab
from graph.build import LexiconGraph

def build_definition_evidence(g: LexiconGraph, vocab: TextVocab, source_words: tuple[int,...], max_evidence: int=8):
    if max_evidence < 1: raise ValueError("max_evidence must be positive")
    evidence: dict[int,list[list[int]]] = {}
    source_set=set(source_words)
    for source_idx in sorted(source_set):
        source_word=g.words[source_idx]; tokens=g.entries[source_word].tokens
        targets={g.word_to_idx[token] for token in tokens if token in g.word_to_idx and token != source_word}
        for target_idx in targets:
            target_word=g.words[target_idx]; target_vocab_id=vocab.token_to_idx[target_word]
            bucket=evidence.setdefault(target_vocab_id,[])
            if len(bucket) < max_evidence:
                cleaned=tuple(token for token in tokens if token != target_word)
                encoded=vocab.encode(cleaned)
                if encoded: bucket.append(encoded)
    counts=[len(evidence.get(vocab.token_to_idx[word],[])) for word in g.words]
    return evidence,{"source_scope":"train definitions only","target_token_removed":True,"max_evidence":max_evidence,"n_words_with_evidence":sum(c>0 for c in counts),"n_words_without_evidence":sum(c==0 for c in counts)}

from experiments.exp16_multistep_composition.microlexicon import build_microlexicon

def test_microlexicon_holds_all_triples_out_and_has_unique_words():
    entries,parts,metadata=build_microlexicon(8,0)
    assert len({e.word for e in entries})==len(entries)
    assert all(metadata[i]["depth"]==3 for i in parts["test_triple"])
    assert all(metadata[i]["depth"]<=2 for i in parts["train"])
    assert set(parts["train"]).isdisjoint(parts["test_triple"])

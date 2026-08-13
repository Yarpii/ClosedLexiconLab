from experiments.exp16_multistep_composition.microlexicon import build_microlexicon

def test_every_triple_has_reverse_drop_and_other_stem_controls():
    _,parts,metadata=build_microlexicon(5,0); keys={(m["stem"],m["operations"]) for m in metadata.values()}; stems=sorted({m["stem"] for m in metadata.values()})
    for i in parts["test_triple"]:
        m=metadata[i]
        assert (m["stem"],tuple(reversed(m["operations"]))) in keys
        assert (m["stem"],m["operations"][:-1]) in keys
        assert any((stem,m["operations"]) in keys for stem in stems if stem!=m["stem"])

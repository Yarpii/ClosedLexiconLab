from experiments.exp16_multistep_composition.microlexicon import build_microlexicon

def test_triple_targets_are_longer_than_any_primitive_training_target():
    entries,parts,_=build_microlexicon(5,0)
    assert max(len(entries[i].tokens) for i in parts["train"]) <= 3
    assert {len(entries[i].tokens) for i in parts["test_triple"]} == {4}

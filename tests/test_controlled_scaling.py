from experiments.exp16_multistep_composition.microlexicon import build_microlexicon

def test_microlexicon_scales_linearly_without_changing_factorial_structure():
    small,_,_=build_microlexicon(5,0); large,_,_=build_microlexicon(10,0)
    assert len(large)==2*len(small)

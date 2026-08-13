from experiments.exp13_semantic_affix.pairs import base_for, lexicon_affix_pairs, move_affix_on_real_base


def test_affix_pair_extraction_is_conservative():
    words=("known","unknown","aware","awareness","random")
    pairs=lexicon_affix_pairs(words)
    assert pairs["un-prefix"] == [(0,1)]
    assert pairs["ness-suffix"] == [(2,3)]


def test_base_and_moved_affix_helpers():
    assert base_for("unknown","un","prefix") == "known"
    assert base_for("awareness","ness","suffix") == "aware"
    assert move_affix_on_real_base("known","un","prefix") == "knownun"
    assert move_affix_on_real_base("aware","ness","suffix") == "nessaware"

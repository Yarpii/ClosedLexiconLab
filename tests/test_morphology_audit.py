from experiments.exp9_morphology_audit.families import family_key,family_split

def test_common_inflections_share_family_key():
    assert family_key("abilities")==family_key("ability")
    assert family_key("playing")==family_key("played")

def test_family_split_is_deterministic_and_disjoint():
    words=("ability","abilities","act","acted","acting","state","states","power","powers","kind")
    a,_=family_split(words,3,.6,.2); b,_=family_split(words,3,.6,.2); assert a==b
    keys={p:{family_key(words[i]) for i in a[p]} for p in a}
    assert not keys["train"]&keys["val"]; assert not keys["train"]&keys["test"]; assert not keys["val"]&keys["test"]

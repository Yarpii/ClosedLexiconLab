from data.audit import audit,canonicalize,near_duplicate_pairs,strict_split
from data.loader import Entry

def entry(word,definition): return Entry(word,definition,tuple(definition.split()))

def test_canonical_ids_are_stable_and_quality_is_flagged():
    records=canonicalize([entry("alpha","alpha")],"fixture")
    assert records==canonicalize([entry("alpha","alpha")],"fixture")
    assert records[0].stable_id==canonicalize([entry("alpha","alpha")],"moved/path")[0].stable_id
    assert "self_only_definition" in records[0].quality_flags

def test_near_duplicates_and_families_never_cross_strict_split():
    entries=[entry("clear","easy to understand"),entry("clearly","easy to understand fully"),entry("other","easy to understand"),entry("fourth","completely different idea")]
    records,groups,_=audit(entries,"fixture"); split=strict_split(groups,0,.5,.25); owner={i:p for p,ids in split.items() for i in ids}
    assert owner[0]==owner[1]==owner[2]
    assert near_duplicate_pairs(records)

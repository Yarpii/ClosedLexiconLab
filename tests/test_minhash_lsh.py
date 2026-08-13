from data.audit import canonicalize
from data.loader import Entry
from data.minhash_lsh import definition_shingles,disk_backed_near_duplicate_pairs,jaccard

def test_shingles_include_order_and_exact_jaccard():
    left=definition_shingles(("a","clear","idea")); right=definition_shingles(("a","idea","clear"))
    assert left!=right and jaccard(left,left)==1.0

def test_disk_index_recovers_near_duplicates_without_skipping(tmp_path):
    entries=[]
    for i in range(100): entries.append(Entry(f"w{i}","",("shared","meaning",f"topic{i}")))
    entries += [Entry("copy-a","",("shared","meaning","topic3","detail")),Entry("copy-b","",("shared","meaning","topic7","detail"))]
    records=canonicalize(entries,"fixture"); pairs,diagnostics=disk_backed_near_duplicate_pairs(records,.70,tmp_path/"index.sqlite")
    assert (3,100) in pairs and (7,101) in pairs
    assert diagnostics["skipped_buckets"]==0
    pairs_again,_=disk_backed_near_duplicate_pairs(records,.70,tmp_path/"index-again.sqlite")
    assert pairs_again==pairs

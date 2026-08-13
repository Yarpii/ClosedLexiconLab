from data.audit import strict_split

def test_strict_split_balances_large_unequal_groups():
    groups=[]; cursor=0
    for size in [50]*10+[5]*100+[1]*1000:
        groups.append(list(range(cursor,cursor+size))); cursor+=size
    split=strict_split(groups,0)
    assert sum(map(len,split.values()))==cursor
    assert max(abs(len(split[k])/cursor-t) for k,t in {"train":.7,"val":.15,"test":.15}.items())<.03

"""Scalable, deterministic lexicon canonicalization and leakage audit."""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from data.loader import Entry
from data.tokenizer import normalize_text
from experiments.exp9_morphology_audit.families import family_key
from experiments.exp13_semantic_affix.pairs import lexicon_affix_pairs
from data.minhash_lsh import disk_backed_near_duplicate_pairs


@dataclass(frozen=True)
class CanonicalRecord:
    stable_id: str
    word: str
    normalized_word: str
    definition: str
    normalized_definition: str
    tokens: tuple[str, ...]
    source: str
    quality_flags: tuple[str, ...]


class UnionFind:
    def __init__(self,n): self.parent=list(range(n)); self.size=[1]*n
    def find(self,x):
        while self.parent[x]!=x: self.parent[x]=self.parent[self.parent[x]]; x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a; self.size[a]+=self.size[b]


def quality_flags(entry: Entry) -> tuple[str,...]:
    flags=[]; tokens=entry.tokens
    if len(tokens)<3: flags.append("very_short_definition")
    if len(tokens)>80: flags.append("very_long_definition")
    if entry.word in tokens: flags.append("contains_headword")
    if tokens and set(tokens)=={entry.word}: flags.append("self_only_definition")
    if not any(char.isalpha() for char in entry.definition): flags.append("no_alphabetic_content")
    return tuple(flags)


def canonicalize(entries: list[Entry],source: str) -> list[CanonicalRecord]:
    records=[]
    for entry in entries:
        word=normalize_text(entry.word); definition=normalize_text(entry.definition)
        # Content identity must survive moving the dataset between machines. Source
        # provenance is stored separately and deliberately not part of the ID.
        digest=hashlib.sha256(f"{word}\0{definition}".encode()).hexdigest()[:20]
        records.append(CanonicalRecord(digest,entry.word,word,entry.definition,definition,entry.tokens,source,quality_flags(entry)))
    return records


def simhash(tokens: tuple[str,...]) -> int:
    counts=Counter(tokens); accum=[0]*64
    for token,count in counts.items():
        value=int.from_bytes(hashlib.blake2b(token.encode(),digest_size=8).digest(),"big")
        for bit in range(64): accum[bit] += count if value&(1<<bit) else -count
    return sum((1<<bit) for bit,value in enumerate(accum) if value>=0)


def near_duplicate_pairs(records,threshold=.85):
    """Approximate candidate generation via 4 SimHash bands, exact Jaccard verification."""
    buckets=defaultdict(list); token_sets=[set(r.tokens) for r in records]
    for i,record in enumerate(records):
        value=simhash(record.tokens)
        for band in range(4): buckets[(band,(value>>(band*16))&0xffff)].append(i)
    candidates=set()
    for members in buckets.values():
        if len(members)>200: continue
        for pos,a in enumerate(members):
            for b in members[pos+1:]: candidates.add((min(a,b),max(a,b)))
    output=[]
    for a,b in candidates:
        left,right=token_sets[a],token_sets[b]; union=len(left|right)
        if union and len(left&right)/union>=threshold: output.append((a,b))
    return sorted(output)


def simhash_bucket_diagnostics(records, max_bucket=200):
    buckets=defaultdict(int)
    for record in records:
        value=simhash(record.tokens)
        for band in range(4): buckets[(band,(value>>(band*16))&0xffff)]+=1
    sizes=list(buckets.values())
    return {"n_buckets":len(sizes),"max_bucket_size":max(sizes,default=0),
        "p99_bucket_size":int(np_percentile(sizes,99)),
        "records_in_oversized_buckets":sum(size for size in sizes if size>max_bucket),
        "oversized_bucket_count":sum(size>max_bucket for size in sizes)}


def np_percentile(values, percentile):
    if not values:return 0
    ordered=sorted(values); position=int(round((len(ordered)-1)*percentile/100))
    return ordered[position]


def affix_inventory(words, min_root=4):
    """Count observed forms and actual lexicon base/derived pairs for broad affixes."""
    rules={"un-prefix":("un","prefix"),"re-prefix":("re","prefix"),"dis-prefix":("dis","prefix"),"non-prefix":("non","prefix"),
        "less-suffix":("less","suffix"),"ness-suffix":("ness","suffix"),"ly-suffix":("ly","suffix"),"ing-suffix":("ing","suffix"),"ed-suffix":("ed","suffix"),"er-suffix":("er","suffix"),"able-suffix":("able","suffix"),"ment-suffix":("ment","suffix"),"tion-suffix":("tion","suffix")}
    word_set=set(words); output={}
    for name,(affix,position) in rules.items():
        forms=[]; pairs=[]
        for word in words:
            matches=word.startswith(affix) if position=="prefix" else word.endswith(affix)
            if not matches:continue
            root=word[len(affix):] if position=="prefix" else word[:-len(affix)]
            forms.append(word)
            if len(root)>=min_root and root in word_set:pairs.append((root,word))
        output[name]={"forms":len(forms),"base_derived_pairs":len(pairs)}
    return output


def affix_split_power(records, groups, seeds=(0,1,2), min_train=20, min_test=10):
    words=tuple(r.normalized_word for r in records); inventory=affix_inventory(words); word_index={w:i for i,w in enumerate(words)}; result={}
    for seed in seeds:
        split=strict_split(groups,seed); owner={idx:part for part,ids in split.items() for idx in ids}; per={}
        for name,counts in inventory.items():
            # Reconstruct roots using the name's encoded affix and position.
            affix=name.split("-")[0]; position=name.split("-")[1]
            by_part=Counter()
            for word in words:
                matches=word.startswith(affix) if position=="prefix" else word.endswith(affix)
                if not matches:continue
                root=word[len(affix):] if position=="prefix" else word[:-len(affix)]
                if root in word_index and owner[word_index[root]]==owner[word_index[word]]: by_part[owner[word_index[word]]]+=1
            per[name]={"train_pairs":by_part["train"],"test_pairs":by_part["test"],"powered":by_part["train"]>=min_train and by_part["test"]>=min_test}
        result[str(seed)]=per
    return result


def leakage_groups(records, database_path=None):
    uf=UnionFind(len(records)); words=tuple(r.normalized_word for r in records); by_family={}
    for i,word in enumerate(words):
        key=family_key(word)
        if key in by_family: uf.union(i,by_family[key])
        else: by_family[key]=i
    # Prefix relatives missed by the conservative suffix family key.
    word_index={word:i for i,word in enumerate(words)}
    for i,word in enumerate(words):
        for prefix in ("un","re","dis","non"):
            if word.startswith(prefix) and word[len(prefix):] in word_index: uf.union(i,word_index[word[len(prefix):]])
    exact={}
    for i,record in enumerate(records):
        if record.normalized_definition in exact: uf.union(i,exact[record.normalized_definition])
        else: exact[record.normalized_definition]=i
    near,lsh_diagnostics=disk_backed_near_duplicate_pairs(records,database_path=database_path)
    for a,b in near: uf.union(a,b)
    groups=defaultdict(list)
    for i in range(len(records)): groups[uf.find(i)].append(i)
    return list(groups.values()),near,lsh_diagnostics


def strict_split(groups,seed,train_frac=.70,val_frac=.15):
    ordered=[list(group) for group in groups]; random.Random(seed).shuffle(ordered); ordered.sort(key=len,reverse=True)
    target={"train":sum(map(len,ordered))*train_frac,"val":sum(map(len,ordered))*val_frac,"test":sum(map(len,ordered))*(1-train_frac-val_frac)}; parts={k:[] for k in target}
    for group in ordered:
        # Fill by relative capacity, not absolute record deficit. Absolute deficit
        # sends nearly every large group to train before val/test receive anything.
        part=max(target,key=lambda k:(target[k]-len(parts[k]))/target[k]); parts[part].extend(group)
    return {k:tuple(sorted(v)) for k,v in parts.items()}


def audit(entries: list[Entry],source: str,database_path=None):
    records=canonicalize(entries,source); groups,near,lsh_diagnostics=leakage_groups(records,database_path); definitions=Counter(r.normalized_definition for r in records); flags=Counter(flag for r in records for flag in r.quality_flags); words=tuple(r.normalized_word for r in records); pairs=lexicon_affix_pairs(words)
    outgoing={base for values in pairs.values() for base,_ in values}; incoming={derived for values in pairs.values() for _,derived in values}; chains=[]
    next_pairs=defaultdict(list)
    for affix,values in pairs.items():
        for base,derived in values: next_pairs[base].append((affix,derived))
    for first,values in pairs.items():
        for base,middle in values:
            for second,end in next_pairs.get(middle,[]): chains.append((first,second,base,middle,end))
    sizes=sorted(map(len,groups),reverse=True)
    report={"source":source,"n_records":len(records),"n_unique_words":len(set(words)),"quality_flags":dict(flags),"exact_duplicate_definition_groups":sum(1 for n in definitions.values() if n>1),"near_duplicate_pairs":len(near),"minhash_lsh":lsh_diagnostics,"strict_group_count":len(groups),"largest_strict_group":max(sizes),"records_in_groups_over_100":sum(size for size in sizes if size>100),"top_10_group_sizes":sizes[:10],"affix_pair_counts":{k:len(v) for k,v in pairs.items()},"affix_inventory":affix_inventory(words),"affix_split_power":affix_split_power(records,groups),"n_affix_chain_steps":len(chains),"n_words_in_affix_pairs":len(outgoing|incoming),"definition_length":{"min":min(len(r.tokens) for r in records),"mean":sum(len(r.tokens) for r in records)/len(records),"max":max(len(r.tokens) for r in records)}}
    return records,groups,report

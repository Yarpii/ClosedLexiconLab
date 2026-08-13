"""Deterministic factorial lexicon with held-out operation combinations."""
from __future__ import annotations

import itertools

from data.loader import Entry


OPERATIONS = {"ly": "manner", "ness": "state", "less": "without"}


def alpha_name(index: int) -> str:
    chars=[]; value=index
    while True:
        chars.append(chr(ord("a")+value%26)); value=value//26-1
        if value<0: break
    return "zav"+"".join(reversed(chars))+"q"


def build_microlexicon(n_stems: int, seed: int):
    entries=[]; metadata={}; parts={"train":[],"val":[],"test_double":[],"test_triple":[]}
    for stem_idx in range(n_stems):
        stem=alpha_name(stem_idx); concept=f"concept{stem_idx}"
        forms=[()]
        forms += [(op,) for op in OPERATIONS]
        forms += list(itertools.permutations(OPERATIONS,2))
        forms += list(itertools.permutations(OPERATIONS,3))
        for operations in forms:
            word=stem+"".join(operations); tokens=(concept,)+tuple(OPERATIONS[op] for op in operations)
            index=len(entries); entries.append(Entry(word," ".join(tokens),tokens)); metadata[index]={"stem":stem,"operations":operations,"depth":len(operations)}
            if len(operations)<=1: part="train"
            elif len(operations)==2:
                bucket=(stem_idx*7+sum(ord(c) for c in "".join(operations))+seed)%5
                part="train" if bucket<3 else ("val" if bucket==3 else "test_double")
            else: part="test_triple"
            parts[part].append(index)
    return entries,{key:tuple(value) for key,value in parts.items()},metadata

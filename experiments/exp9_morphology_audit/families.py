"""Conservative deterministic orthographic family grouping."""
from __future__ import annotations
import random
from collections import defaultdict

SUFFIXES = (
    "ational", "fulness", "ousness", "iveness", "ization", "isation",
    "ingly", "edly", "ation", "ition", "tion", "sion", "ment", "ness",
    "able", "ible", "ally", "ity", "ive", "ous", "ful", "less",
    "ing", "ied", "ies", "ed", "ly", "es", "s",
)

def family_key(word: str) -> str:
    text="".join(char for char in word.lower() if char.isalpha())
    for _ in range(2):
        previous=text
        for suffix in SUFFIXES:
            if text.endswith(suffix) and len(text)-len(suffix)>=4:
                text=text[:-len(suffix)]
                if suffix in {"ied","ies"}: text += "y"
                elif suffix in {"ing","ed"} and len(text)>=3 and text[-1]==text[-2]: text=text[:-1]
                break
        if text==previous: break
    return text

def family_split(words: tuple[str,...], seed: int, train_frac=.70, val_frac=.15):
    groups=defaultdict(list)
    for index,word in enumerate(words): groups[family_key(word)].append(index)
    families=list(groups.items()); random.Random(seed).shuffle(families)
    target_train=int(len(words)*train_frac); target_val=int(len(words)*val_frac)
    train=[]; val=[]; test=[]
    for _,members in families:
        if len(train)<target_train: train.extend(members)
        elif len(val)<target_val: val.extend(members)
        else: test.extend(members)
    return {"train":tuple(train),"val":tuple(val),"test":tuple(test)},groups

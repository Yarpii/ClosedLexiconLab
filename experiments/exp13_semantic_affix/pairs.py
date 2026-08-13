"""Conservative real base/derived pairs available inside the lexicon."""
from __future__ import annotations


AFFIX_RULES = {
    "un-prefix": ("un", "prefix"),
    "ness-suffix": ("ness", "suffix"),
    "ly-suffix": ("ly", "suffix"),
    "ing-suffix": ("ing", "suffix"),
    "ed-suffix": ("ed", "suffix"),
}


def base_for(word: str, affix: str, position: str) -> str | None:
    if position == "prefix" and word.startswith(affix):
        base = word[len(affix):]
    elif position == "suffix" and word.endswith(affix):
        base = word[:-len(affix)]
    else:
        return None
    return base if len(base) >= 4 else None


def lexicon_affix_pairs(words: tuple[str, ...]) -> dict[str, list[tuple[int, int]]]:
    index = {word: i for i, word in enumerate(words)}
    output = {}
    for name, (affix, position) in AFFIX_RULES.items():
        pairs = []
        for derived_idx, word in enumerate(words):
            base = base_for(word, affix, position)
            if base in index:
                pairs.append((index[base], derived_idx))
        output[name] = pairs
    return output


def move_affix_on_real_base(base: str, affix: str, position: str) -> str:
    return base + affix if position == "prefix" else affix + base

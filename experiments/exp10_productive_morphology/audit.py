"""Utilities for auditing what a mean-pooled character encoder can represent."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from models.corruption_model import pad_token_batch


AFFIX_TASKS = (
    ("un", "prefix", ("not", "having", "a", "quality")),
    ("less", "suffix", ("without", "a", "quality")),
    ("ness", "suffix", ("state", "or", "quality")),
    ("er", "suffix", ("person", "that", "performs", "an", "action")),
    ("ly", "suffix", ("in", "a", "manner")),
)


def apply_affix(stem: str, affix: str, position: str) -> str:
    return affix + stem if position == "prefix" else stem + affix


def move_affix(stem: str, affix: str, position: str) -> str:
    return stem + affix if position == "prefix" else affix + stem


def shuffled_characters(word: str, seed: int) -> str:
    chars = list(word)
    rng = random.Random(seed)
    rng.shuffle(chars)
    shuffled = "".join(chars)
    if shuffled == word and len(chars) > 1:
        shuffled = word[1:] + word[0]
    return shuffled


def encode_strings(model, strings: list[str], device) -> torch.Tensor:
    """Run novel strings through the learned character mean and word MLP."""
    if hasattr(model, "encode_character_strings"):
        return model.encode_character_strings(strings, device)
    rows = []
    for word in strings:
        unknown = set(word) - set(model.char_to_idx)
        if unknown:
            raise ValueError(f"characters absent from training alphabet: {sorted(unknown)}")
        rows.append([model.char_to_idx[char] for char in word])
    max_len = max(map(len, rows))
    ids = torch.zeros((len(rows), max_len), dtype=torch.long, device=device)
    lengths = torch.tensor([len(row) for row in rows], device=device)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, device=device)
    char_repr = model._masked_mean(model.char_embedding(ids), ids, lengths)
    return model.word_encoder(char_repr)


def build_nonce_cases(stems: list[str], seed: int) -> list[dict]:
    cases = []
    for stem_index, stem in enumerate(stems):
        for label, (affix, position, _) in enumerate(AFFIX_TASKS):
            canonical = apply_affix(stem, affix, position)
            cases.append({
                "stem": stem,
                "affix": affix,
                "position": position,
                "label": label,
                "canonical": canonical,
                "moved": move_affix(stem, affix, position),
                "shuffled": shuffled_characters(canonical, seed * 10000 + stem_index * 100 + label),
            })
    return cases


def audit_model(model, vocab, stems: list[str], device, seed: int) -> dict:
    cases = build_nonce_cases(stems, seed)
    templates = [vocab.encode(tokens) for _, _, tokens in AFFIX_TASKS]
    if any(not ids for ids in templates):
        raise ValueError("an affix meaning template is empty in this vocabulary")
    padded, lengths = pad_token_batch(templates, vocab.pad_idx, device=device)
    model.eval()
    with torch.no_grad():
        definitions = F.normalize(model.encode_definition(padded, lengths), dim=-1)

    variant_metrics = {}
    all_representations = {}
    for variant in ("canonical", "moved", "shuffled"):
        strings = [case[variant] for case in cases]
        with torch.no_grad():
            representations = F.normalize(encode_strings(model, strings, device), dim=-1)
            scores = representations @ definitions.T
        labels = torch.tensor([case["label"] for case in cases], device=device)
        predictions = scores.argmax(dim=1)
        ranks = (torch.argsort(scores, dim=1, descending=True) == labels[:, None]).nonzero()[:, 1] + 1
        variant_metrics[variant] = {
            "accuracy": float((predictions == labels).float().mean()),
            "mrr": float((1.0 / ranks.float()).mean()),
            "mean_correct_score": float(scores.gather(1, labels[:, None]).mean()),
        }
        all_representations[variant] = representations

    canonical = all_representations["canonical"]
    moved = all_representations["moved"]
    shuffled = all_representations["shuffled"]
    moved_delta = (canonical - moved).abs()
    shuffled_delta = (canonical - shuffled).abs()
    tolerance = 1e-6
    examples = []
    for i, case in enumerate(cases[:10]):
        examples.append({**case,
            "canonical_moved_max_abs_delta": float(moved_delta[i].max()),
            "canonical_shuffled_max_abs_delta": float(shuffled_delta[i].max()),
        })
    return {
        "n_stems": len(stems), "n_affixes": len(AFFIX_TASKS), "n_cases": len(cases),
        "chance_accuracy": 1.0 / len(AFFIX_TASKS),
        "variants": variant_metrics,
        "invariance": {
            "canonical_vs_moved_max_abs_delta": float(moved_delta.max()),
            "canonical_vs_shuffled_max_abs_delta": float(shuffled_delta.max()),
            "numerical_tolerance": tolerance,
            "canonical_vs_moved_equal_within_tolerance_fraction": float((moved_delta.max(dim=1).values < tolerance).float().mean()),
            "canonical_vs_shuffled_equal_within_tolerance_fraction": float((shuffled_delta.max(dim=1).values < tolerance).float().mean()),
        },
        "examples": examples,
    }

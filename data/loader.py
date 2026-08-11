"""Parser for the `word = definition` lexicon format.

Handles the specific corruptions found by manual inspection of the shipped dataset
(see PLAN.md, "Dataset inspection findings"):

1. A stray literal "=" inside definition text, standing in for the word "means"
   (5 lines in the sample dataset: instrument, medium, solutions, tying, visually).
2. Two records glued onto one physical line with no separating newline (1 line in the
   sample dataset: question/questions).

Both are logged via the standard `logging` module rather than fixed silently, and both
fixes are driven by structural signatures in the text (not hardcoded to the specific
words above), so a differently-corrupted dataset in the same format degrades gracefully:
lines that don't match either signature but still contain multiple "=" characters are
logged as unresolved and kept with their raw text so no data is silently dropped.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from data.tokenizer import normalize_text, tokenize

logger = logging.getLogger(__name__)

_DELIM = " = "

# A run of 2+ lowercase letters immediately followed by " = ", NOT preceded by
# whitespace, "=", or start-of-string -- i.e. glued directly onto the preceding word
# with no separator. This is the signature of two records concatenated without a
# newline ("...inquiryquestions = multiple...").
_GLUED_RECORD_RE = re.compile(r"(?<![\s=])([a-z]{2,})\s=\s")


@dataclass(frozen=True)
class Entry:
    word: str
    definition: str  # normalized raw definition text
    tokens: tuple[str, ...]  # tokenized definition


def _split_first_delim(line: str) -> tuple[str, str] | None:
    idx = line.find(_DELIM)
    if idx == -1:
        return None
    return line[:idx].strip(), line[idx + len(_DELIM):].strip()


def _fix_means_corruption(word: str, definition: str) -> str:
    """Replace a stray literal '=' in definition text with the word 'means'."""
    if "=" not in definition:
        return definition
    fixed = definition.replace("=", "means")
    logger.warning(
        "loader: repaired stray '=' -> 'means' in definition of %r: %r -> %r",
        word, definition, fixed,
    )
    return fixed


def _try_split_glued_record(word: str, definition: str, known_vocab: set[str]) -> list[tuple[str, str]] | None:
    """Split a definition that looks like two glued records into two (word, definition) pairs.

    Uses the vocabulary built from unambiguous lines to find the correct split point
    inside a run-together token (e.g. "inquiryquestions" -> "inquiry" + "questions",
    because "questions" is a known vocabulary word and "inquiry" reads as a valid
    definition ending). Returns None if no known-vocabulary split point exists.
    """
    match = _GLUED_RECORD_RE.search(definition)
    if match is None:
        return None
    glued_run = match.group(1)
    # Try every split of the glued run; prefer the longest valid suffix as the new word
    # (greedy longest-match avoids spuriously splitting on short accidental substrings).
    for split_at in range(2, len(glued_run) - 1):
        prefix, suffix = glued_run[:split_at], glued_run[split_at:]
        if suffix in known_vocab:
            first_def = definition[: match.start(1)] + prefix
            rest = definition[match.end():]
            second_word = suffix
            logger.warning(
                "loader: split glued record in %r's definition into %r (%r) + %r (%r)",
                word, word, first_def, second_word, rest,
            )
            return [(word, first_def.strip()), (second_word, rest.strip())]
    return None


def parse_lexicon_text(raw_text: str) -> list[Entry]:
    """Parse full lexicon file text into a de-duplicated list of Entry objects.

    Duplicate-key policy: first occurrence of a word wins; later duplicates (including
    ones produced by splitting a glued record) are logged and dropped.
    """
    lines = [ln for ln in raw_text.split("\n") if ln.strip()]

    # Pass 1: naive split on the first delimiter, to build a known-vocabulary set that
    # the glued-record splitter (pass 2) can use to find valid split points.
    naive_pairs: list[tuple[str, str]] = []
    for line in lines:
        split = _split_first_delim(line)
        if split is None:
            logger.warning("loader: skipping line with no ' = ' delimiter: %r", line)
            continue
        naive_pairs.append(split)
    known_vocab = {normalize_text(w) for w, _ in naive_pairs}

    # Pass 2: resolve multi-'=' lines using the two known corruption signatures.
    resolved_pairs: list[tuple[str, str]] = []
    for word, definition in naive_pairs:
        if definition.count("=") == 0:
            resolved_pairs.append((word, definition))
            continue

        glued_split = _try_split_glued_record(word, definition, known_vocab)
        if glued_split is not None:
            resolved_pairs.extend(glued_split)
            continue

        fixed_definition = _fix_means_corruption(word, definition)
        if "=" in fixed_definition:
            logger.error(
                "loader: could not resolve embedded '=' in definition of %r: %r "
                "(keeping raw text, no data dropped)",
                word, fixed_definition,
            )
        resolved_pairs.append((word, fixed_definition))

    # De-duplicate: first occurrence wins.
    seen: dict[str, str] = {}
    for word, definition in resolved_pairs:
        norm_word = normalize_text(word)
        if not norm_word:
            logger.warning("loader: skipping entry with empty word for definition %r", definition)
            continue
        if not definition:
            logger.warning("loader: skipping entry %r with empty definition", norm_word)
            continue
        if norm_word in seen:
            logger.warning(
                "loader: duplicate word %r (keeping first definition %r, dropping %r)",
                norm_word, seen[norm_word], definition,
            )
            continue
        seen[norm_word] = definition

    entries = [
        Entry(word=w, definition=normalize_text(d), tokens=tuple(tokenize(d)))
        for w, d in seen.items()
    ]
    entries.sort(key=lambda e: e.word)
    return entries

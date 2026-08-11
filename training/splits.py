"""Train/val/test splitting for edge-level and node-level (inductive) evaluation.

Split artifacts are saved as word pairs (not raw indices) so they stay interpretable
and reproducible independent of any future change to node-index assignment.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from graph.build import LexiconGraph

DEFAULT_TRAIN_FRAC = 0.70
DEFAULT_VAL_FRAC = 0.15
# remaining 0.15 -> test. 70/15/15 gives a test set large enough (~1600-1900 edges on
# this graph) for stable ranking metrics (MRR/Hits@K) while still leaving the model a
# realistic majority of the ~11-12k edges to learn structure from.


@dataclass(frozen=True)
class EdgeSplit:
    train_edges: tuple[tuple[int, int], ...]
    val_edges: tuple[tuple[int, int], ...]
    test_edges: tuple[tuple[int, int], ...]
    seed: int


def split_edges(
    g: LexiconGraph,
    seed: int,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    val_frac: float = DEFAULT_VAL_FRAC,
) -> EdgeSplit:
    edges = list(g.edges)
    rng = random.Random(seed)
    rng.shuffle(edges)
    n = len(edges)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = edges[:n_train]
    val = edges[n_train : n_train + n_val]
    test = edges[n_train + n_val :]
    return EdgeSplit(tuple(train), tuple(val), tuple(test), seed=seed)


@dataclass(frozen=True)
class InductiveSplit:
    """Held-out nodes are entirely absent from the train graph; every edge touching
    one (as source or target) is routed to the inductive test set instead. This tests
    generalization to nodes/relations never seen during training, not just held-out
    edges between otherwise-seen nodes.
    """

    held_out_nodes: frozenset[int]
    train_edges: tuple[tuple[int, int], ...]
    inductive_test_edges: tuple[tuple[int, int], ...]
    seed: int


def inductive_node_split(g: LexiconGraph, seed: int, held_out_frac: float = 0.10) -> InductiveSplit:
    rng = random.Random(seed)
    nodes = list(range(g.n_nodes))
    rng.shuffle(nodes)
    n_held = int(len(nodes) * held_out_frac)
    held_out = frozenset(nodes[:n_held])
    train_edges = tuple(e for e in g.edges if e[0] not in held_out and e[1] not in held_out)
    inductive_test_edges = tuple(e for e in g.edges if e[0] in held_out or e[1] in held_out)
    return InductiveSplit(held_out, train_edges, inductive_test_edges, seed=seed)


def _edges_to_words(g: LexiconGraph, edges: tuple[tuple[int, int], ...]) -> list[list[str]]:
    return [[g.words[u], g.words[v]] for u, v in edges]


def _words_to_edges(g: LexiconGraph, pairs: list[list[str]]) -> tuple[tuple[int, int], ...]:
    return tuple((g.word_to_idx[u], g.word_to_idx[v]) for u, v in pairs)


def save_edge_split(g: LexiconGraph, split: EdgeSplit, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": split.seed,
        "train": _edges_to_words(g, split.train_edges),
        "val": _edges_to_words(g, split.val_edges),
        "test": _edges_to_words(g, split.test_edges),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_edge_split(g: LexiconGraph, path: str | Path) -> EdgeSplit:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return EdgeSplit(
        train_edges=_words_to_edges(g, payload["train"]),
        val_edges=_words_to_edges(g, payload["val"]),
        test_edges=_words_to_edges(g, payload["test"]),
        seed=payload["seed"],
    )


def save_inductive_split(g: LexiconGraph, split: InductiveSplit, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": split.seed,
        "held_out_nodes": sorted(g.words[n] for n in split.held_out_nodes),
        "train": _edges_to_words(g, split.train_edges),
        "inductive_test": _edges_to_words(g, split.inductive_test_edges),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class WordSplit:
    """Word-level split for Experiment 2 (definition consistency), independent of the
    edge-level split used in Experiment 1.
    """

    train_words: tuple[int, ...]
    val_words: tuple[int, ...]
    test_words: tuple[int, ...]
    seed: int


def split_words(
    g: LexiconGraph, seed: int, train_frac: float = DEFAULT_TRAIN_FRAC, val_frac: float = DEFAULT_VAL_FRAC
) -> WordSplit:
    words = list(range(g.n_nodes))
    rng = random.Random(seed)
    rng.shuffle(words)
    n = len(words)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return WordSplit(
        train_words=tuple(words[:n_train]),
        val_words=tuple(words[n_train : n_train + n_val]),
        test_words=tuple(words[n_train + n_val :]),
        seed=seed,
    )


def induced_subgraph_edges(g: LexiconGraph, allowed_nodes: set[int] | frozenset[int]) -> tuple[tuple[int, int], ...]:
    """Edges with both endpoints in allowed_nodes -- used to compute train-only degree
    and neighborhood statistics for Experiment 2's corruption generator, so that hard
    corruption candidates for a val/test word are never informed by that word's own
    (or other val/test words') graph connectivity.
    """
    return tuple(e for e in g.edges if e[0] in allowed_nodes and e[1] in allowed_nodes)


@dataclass(frozen=True)
class InductiveContextSplit:
    """Warm-start inductive split, the standard GraphSAGE-style protocol: held-out
    nodes keep a fraction of their real edges visible as *message-passing context*
    (so the model can compute a representation for them at all -- a hand-rolled
    aggregator has no per-node ID table to fall back on) while the rest are
    "probe" edges, never seen by the model in any form (not in the loss, not in the
    message-passing graph) until they're scored at evaluation time. This is what
    makes the inductive test meaningful rather than automatically degenerate: a fully
    zero-context held-out node has no signal at all to be scored from, which would
    only demonstrate that the model needs *some* graph context -- not whether it can
    use unfamiliar context to generalize.
    """

    held_out_nodes: frozenset[int]
    graph_edges: tuple[tuple[int, int], ...]  # visible to message passing (train edges + held-out context edges)
    loss_train_edges: tuple[tuple[int, int], ...]  # edges among train nodes only -- used for the training loss
    probe_edges: tuple[tuple[int, int], ...]  # held-out node edges, evaluation-only
    seed: int


def inductive_node_split_with_context(
    g: LexiconGraph, seed: int, held_out_frac: float = 0.10, context_frac: float = 0.5
) -> InductiveContextSplit:
    rng = random.Random(seed)
    nodes = list(range(g.n_nodes))
    rng.shuffle(nodes)
    n_held = int(len(nodes) * held_out_frac)
    held_out = frozenset(nodes[:n_held])

    loss_train_edges = tuple(e for e in g.edges if e[0] not in held_out and e[1] not in held_out)
    held_out_incident = [e for e in g.edges if e[0] in held_out or e[1] in held_out]
    rng.shuffle(held_out_incident)
    n_context = int(len(held_out_incident) * context_frac)
    context_edges = tuple(held_out_incident[:n_context])
    probe_edges = tuple(held_out_incident[n_context:])

    return InductiveContextSplit(
        held_out_nodes=held_out,
        graph_edges=loss_train_edges + context_edges,
        loss_train_edges=loss_train_edges,
        probe_edges=probe_edges,
        seed=seed,
    )


def load_inductive_split(g: LexiconGraph, path: str | Path) -> InductiveSplit:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    held_out = frozenset(g.word_to_idx[w] for w in payload["held_out_nodes"])
    return InductiveSplit(
        held_out_nodes=held_out,
        train_edges=_words_to_edges(g, payload["train"]),
        inductive_test_edges=_words_to_edges(g, payload["inductive_test"]),
        seed=payload["seed"],
    )

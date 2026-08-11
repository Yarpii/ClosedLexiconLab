"""Multi-difficulty negative ("corrupted / non-observed") edge sampling.

Design principle (see PLAN.md / README): a sampled negative means the pair was *not
observed* as a definitional dependency in this dataset. It does NOT mean the relation
is semantically impossible -- e.g. a hard-structural negative for `act -> state` might
still be a reasonable English relation that simply wasn't the word chosen when this
particular definition was written. Treat these strictly as training/eval signal for
"reconstructs this specific closed lexicon's edges", not as ground truth about meaning.

All degree/structural statistics used here are computed on the **train graph only**
(never on val/test edges), so negative sampling for any split cannot leak information
about which non-train edges are real.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import networkx as nx

from graph.build import LexiconGraph

NEGATIVE_LEVELS = ("easy", "degree_aware", "hard_structural", "lexical")
REQUIRED_LEVELS = ("easy", "degree_aware", "hard_structural")  # mandatory per spec
N_DEGREE_BUCKETS = 10


@dataclass(frozen=True)
class NegativeSample:
    src: int
    dst: int
    level: str


class NegativeSampler:
    def __init__(
        self,
        g: LexiconGraph,
        train_edges: tuple[tuple[int, int], ...],
        all_edges: tuple[tuple[int, int], ...],
        seed: int,
    ):
        self.g = g
        # Existence-checking set: drawn from ALL real edges (train+val+test), because a
        # "negative" must never accidentally be a real edge from another split -- that
        # would poison the label, not leak split membership (we never expose *which*
        # split an edge belongs to during sampling, only whether it's real at all).
        self.all_edge_set = set(all_edges)
        self.train_graph = nx.DiGraph()
        self.train_graph.add_nodes_from(range(g.n_nodes))
        self.train_graph.add_edges_from(train_edges)
        self.rng = random.Random(seed)
        self._build_degree_buckets()
        self._lexical_cache: dict[int, list[int]] = {}

    def _build_degree_buckets(self) -> None:
        degrees = {
            n: self.train_graph.in_degree(n) + self.train_graph.out_degree(n)
            for n in self.train_graph.nodes
        }
        self.train_degree = degrees
        sorted_nodes = sorted(degrees, key=lambda n: degrees[n])
        bucket_size = max(1, len(sorted_nodes) // N_DEGREE_BUCKETS)
        self.node_bucket: dict[int, int] = {}
        self.bucket_nodes: dict[int, list[int]] = {}
        for i, n in enumerate(sorted_nodes):
            b = min(i // bucket_size, N_DEGREE_BUCKETS - 1)
            self.node_bucket[n] = b
            self.bucket_nodes.setdefault(b, []).append(n)

    def _edge_exists(self, u: int, v: int) -> bool:
        return (u, v) in self.all_edge_set

    def easy_negative(self, u: int, max_tries: int = 100) -> int | None:
        for _ in range(max_tries):
            v = self.rng.randrange(self.g.n_nodes)
            if v != u and not self._edge_exists(u, v):
                return v
        return None

    def degree_aware_negative(self, u: int, v_true: int, max_tries: int = 50) -> int | None:
        bucket = self.node_bucket.get(v_true, 0)
        candidates = self.bucket_nodes.get(bucket, [])
        for _ in range(max_tries):
            if not candidates:
                break
            v = self.rng.choice(candidates)
            if v != u and v != v_true and not self._edge_exists(u, v):
                return v
        return self.easy_negative(u)

    def _two_hop_candidates(self, u: int) -> set[int]:
        candidates: set[int] = set()
        for mid in self.train_graph.successors(u):
            candidates.update(self.train_graph.successors(mid))
        for mid in self.train_graph.predecessors(u):
            candidates.update(self.train_graph.predecessors(mid))
        candidates.discard(u)
        return candidates

    def hard_structural_negative(self, u: int, v_true: int) -> int | None:
        candidates = [
            c for c in self._two_hop_candidates(u) if c != v_true and not self._edge_exists(u, c)
        ]
        if candidates:
            return self.rng.choice(candidates)
        return self.degree_aware_negative(u, v_true)

    def lexical_negative(self, u: int, v_true: int) -> int | None:
        """Optional level 4: candidates from words that co-occur in the definitions of
        u's train-graph neighbors (shared local definitional context), no external
        semantic labels involved -- purely a second hop over the same graph.
        """
        if u not in self._lexical_cache:
            neighbor_words: set[int] = set()
            for mid in list(self.train_graph.successors(u)) + list(self.train_graph.predecessors(u)):
                neighbor_words.update(self.train_graph.successors(mid))
            neighbor_words.discard(u)
            self._lexical_cache[u] = list(neighbor_words)
        candidates = [c for c in self._lexical_cache[u] if c != v_true and not self._edge_exists(u, c)]
        if candidates:
            return self.rng.choice(candidates)
        return self.hard_structural_negative(u, v_true)

    def sample(self, u: int, v_true: int, level: str) -> int | None:
        if level == "easy":
            return self.easy_negative(u)
        if level == "degree_aware":
            return self.degree_aware_negative(u, v_true)
        if level == "hard_structural":
            return self.hard_structural_negative(u, v_true)
        if level == "lexical":
            return self.lexical_negative(u, v_true)
        raise ValueError(f"unknown negative level: {level!r}")

    def generate_negatives(
        self,
        positive_edges: tuple[tuple[int, int], ...],
        levels: tuple[str, ...] = REQUIRED_LEVELS,
        n_per_positive: int = 1,
    ) -> list[NegativeSample]:
        samples: list[NegativeSample] = []
        for u, v_true in positive_edges:
            for level in levels:
                for _ in range(n_per_positive):
                    v = self.sample(u, v_true, level)
                    if v is not None:
                        samples.append(NegativeSample(u, v, level))
        return samples

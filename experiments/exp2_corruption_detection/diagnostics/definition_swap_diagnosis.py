"""Read-only diagnosis of the below-chance ``definition_swap`` result.

This module never trains or modifies CorruptionDetector.  It reconstructs the exact
test corruptions produced by Experiment 2's isolated evaluation RNG stream, runs
inference from the saved checkpoints, and fits only the scalar-feature control
baseline described in the project README.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.adapter import load_default_lexicon
from data.text_vocab import TextVocab, build_text_vocab
from graph.build import LexiconGraph, build_graph
from models.corruption_model import CorruptionDetector, pad_token_batch
from training.corruption import CORRUPTION_LEVELS, CorruptionGenerator
from training.metrics import binary_classification_metrics
from training.negatives import NegativeSampler
from training.splits import induced_subgraph_edges
from training.utils import load_checkpoint, run_metadata, save_json_result, set_seed

FEATURE_NAMES = (
    "length", "embedding_norm", "centroid_cosine_distance",
    "centroid_l2_distance", "mean_token_frequency", "median_token_frequency",
)


def load_word_split(g: LexiconGraph, path: str | Path) -> dict[str, tuple[int, ...]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        part: tuple(g.word_to_idx[w] for w in payload[part])
        for part in ("train", "val", "test")
    }


def compute_centroid(vectors: np.ndarray) -> np.ndarray:
    """Mean vector; callers pass train-split vectors only."""
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2 or not len(vectors):
        raise ValueError("centroid requires a non-empty 2D array")
    return vectors.mean(axis=0)


def paired_summary(own: np.ndarray, borrowed: np.ndarray) -> dict:
    own, borrowed = np.asarray(own, dtype=float), np.asarray(borrowed, dtype=float)
    if own.shape != borrowed.shape:
        raise ValueError("paired arrays must have the same shape")

    def summary(x: np.ndarray) -> dict:
        return {
            "mean": float(np.mean(x)), "median": float(np.median(x)),
            "std": float(np.std(x)), "min": float(np.min(x)),
            "max": float(np.max(x)), "n": int(len(x)),
        }

    return {"own": summary(own), "borrowed": summary(borrowed),
            "borrowed_minus_own": summary(borrowed - own)}


def distribution_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)), "median": float(np.median(values)),
        "std": float(np.std(values)), "min": float(np.min(values)),
        "max": float(np.max(values)), "n": int(len(values)),
    }


def correlation_pair(x: np.ndarray, y: np.ndarray) -> dict:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return {"pearson_r": None, "pearson_p": None,
                "spearman_r": None, "spearman_p": None, "n": int(len(x))}
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    return {"pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
            "spearman_r": float(sr.statistic), "spearman_p": float(sr.pvalue),
            "n": int(len(x))}


def train_token_frequencies(g: LexiconGraph, train_words: tuple[int, ...]) -> Counter[str]:
    return Counter(
        token
        for idx in train_words
        for token in g.entries[g.words[idx]].tokens
    )


def mean_pool(model: CorruptionDetector, vocab: TextVocab,
              token_lists: list[tuple[str, ...]], device: torch.device) -> np.ndarray:
    encoded = [vocab.encode(tokens) for tokens in token_lists]
    padded, lengths = pad_token_batch(encoded, vocab.pad_idx, device=device)
    with torch.no_grad():
        return model.encode_definition(padded, lengths).cpu().numpy()


def scalar_features(tokens: tuple[str, ...], vector: np.ndarray,
                    centroid: np.ndarray, frequencies: Counter[str]) -> np.ndarray:
    counts = np.asarray([frequencies.get(t, 0) for t in tokens], dtype=float)
    if not len(counts):
        counts = np.asarray([0.0])
    vector_norm = float(np.linalg.norm(vector))
    centroid_norm = float(np.linalg.norm(centroid))
    denom = vector_norm * centroid_norm
    cosine_distance = 1.0 - (float(np.dot(vector, centroid)) / denom if denom else 0.0)
    return np.asarray([
        len(tokens), vector_norm, cosine_distance,
        np.linalg.norm(vector - centroid), np.mean(counts), np.median(counts),
    ], dtype=float)


def _generator(g: LexiconGraph, train_words: tuple[int, ...], seed: int,
               stream: int) -> CorruptionGenerator:
    stream_seed = seed + stream * 1_000_000
    edges = induced_subgraph_edges(g, set(train_words))
    sampler = NegativeSampler(g, edges, g.edges, seed=stream_seed)
    return CorruptionGenerator(g, sampler, seed=stream_seed)


def reconstruct_test_swaps(g: LexiconGraph, train_words: tuple[int, ...],
                           test_words: tuple[int, ...], seed: int) -> dict[int, tuple[str, ...]]:
    """Replay the exact evaluation call order used by evaluate_corruption_detector."""
    generator = _generator(g, train_words, seed, stream=2)
    swaps: dict[int, tuple[str, ...]] = {}
    for level in CORRUPTION_LEVELS:
        for word_idx in test_words:
            corrupted = generator.corrupt(word_idx, level)
            if level == "definition_swap":
                swaps[word_idx] = corrupted
    return swaps


def _restricted_train_swaps(g: LexiconGraph, train_words: tuple[int, ...], seed: int) -> dict[int, tuple[str, ...]]:
    """Train-only swap corpus for the scalar baseline (no held-out definitions)."""
    rng = random.Random(seed + 3_000_000)
    swaps = {}
    choices = list(train_words)
    for idx in train_words:
        other = rng.choice(choices)
        while other == idx:
            other = rng.choice(choices)
        swaps[idx] = g.entries[g.words[other]].tokens
    return swaps


def _scores(model: CorruptionDetector, vocab: TextVocab, word_indices: tuple[int, ...],
            token_lists: list[tuple[str, ...]], g: LexiconGraph,
            device: torch.device) -> np.ndarray:
    word_ids = torch.tensor(
        [vocab.token_to_idx[g.words[i]] for i in word_indices],
        dtype=torch.long, device=device,
    )
    padded, lengths = pad_token_batch(
        [vocab.encode(t) for t in token_lists], vocab.pad_idx, device=device
    )
    with torch.no_grad():
        return torch.sigmoid(model(word_ids, padded, lengths)).cpu().numpy()


def _token_detail(model: CorruptionDetector, vocab: TextVocab, tokens: tuple[str, ...],
                  vector: np.ndarray, centroid: np.ndarray,
                  frequencies: Counter[str]) -> dict:
    ids = torch.tensor(vocab.encode(tokens), dtype=torch.long,
                       device=model.token_embedding.weight.device)
    with torch.no_grad():
        norms = torch.linalg.vector_norm(model.token_embedding(ids), dim=1).cpu().tolist()
    features = scalar_features(tokens, vector, centroid, frequencies)
    return {
        "tokens": list(tokens), "token_embedding_norms": norms,
        "token_train_frequencies": [int(frequencies.get(t, 0)) for t in tokens],
        "after_mean_pool": dict(zip(FEATURE_NAMES, features.tolist())),
    }


def diagnose_seed(g: LexiconGraph, vocab: TextVocab, config: dict, seed: int,
                  device: torch.device, shared_sample_words: tuple[str, ...]) -> dict:
    set_seed(seed)
    split_path = Path(config["paths"]["splits_dir"]) / f"exp2_seed{seed}.json"
    split = load_word_split(g, split_path)
    model_cfg = config["model"]
    model = CorruptionDetector(vocab, dim=model_cfg["dim"], dropout=model_cfg["dropout"]).to(device)
    checkpoint = Path(config["paths"]["checkpoints_dir"]) / f"corruption_seed{seed}.pt"
    load_checkpoint(model, checkpoint, device)
    model.eval()

    train_tokens = [g.entries[g.words[i]].tokens for i in split["train"]]
    train_vectors = mean_pool(model, vocab, train_tokens, device)
    centroid = compute_centroid(train_vectors)
    frequencies = train_token_frequencies(g, split["train"])

    test_words = split["test"]
    own_tokens = [g.entries[g.words[i]].tokens for i in test_words]
    swaps = reconstruct_test_swaps(g, split["train"], test_words, seed)
    borrowed_tokens = [swaps[i] for i in test_words]
    own_vectors = mean_pool(model, vocab, own_tokens, device)
    borrowed_vectors = mean_pool(model, vocab, borrowed_tokens, device)
    own_features = np.vstack([
        scalar_features(t, v, centroid, frequencies)
        for t, v in zip(own_tokens, own_vectors)
    ])
    borrowed_features = np.vstack([
        scalar_features(t, v, centroid, frequencies)
        for t, v in zip(borrowed_tokens, borrowed_vectors)
    ])

    own_scores = _scores(model, vocab, test_words, own_tokens, g, device)
    borrowed_scores = _scores(model, vocab, test_words, borrowed_tokens, g, device)
    score_delta = own_scores - borrowed_scores
    neural_metrics = binary_classification_metrics(
        np.concatenate([own_scores, borrowed_scores]),
        np.asarray([1] * len(test_words) + [0] * len(test_words)),
    ).to_dict()
    expected_path = Path(config["paths"]["results_dir"]) / f"exp2_seed{seed}.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))[
        "results"
    ]["definition_swap"]["classification"]
    # CPU/GPU kernels can differ in their last few floating-point digits.
    if not math.isclose(neural_metrics["roc_auc"], expected["roc_auc"], abs_tol=1e-6):
        raise RuntimeError("reconstructed definition_swap examples do not match saved evaluation")

    deltas = borrowed_features - own_features
    correlations = {
        name: correlation_pair(deltas[:, i], score_delta)
        for i, name in enumerate(FEATURE_NAMES)
    }

    train_swaps = _restricted_train_swaps(g, split["train"], seed)
    train_borrowed_tokens = [train_swaps[i] for i in split["train"]]
    train_borrowed_vectors = mean_pool(model, vocab, train_borrowed_tokens, device)
    train_own_features = np.vstack([
        scalar_features(t, v, centroid, frequencies)
        for t, v in zip(train_tokens, train_vectors)
    ])
    train_borrowed_features = np.vstack([
        scalar_features(t, v, centroid, frequencies)
        for t, v in zip(train_borrowed_tokens, train_borrowed_vectors)
    ])
    baseline = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, max_iter=1000))
    baseline.fit(
        np.vstack([train_own_features, train_borrowed_features]),
        np.asarray([1] * len(train_own_features) + [0] * len(train_borrowed_features)),
    )
    baseline_scores = baseline.predict_proba(np.vstack([own_features, borrowed_features]))[:, 1]
    baseline_metrics = binary_classification_metrics(
        baseline_scores, [1] * len(test_words) + [0] * len(test_words)
    ).to_dict()

    sample = []
    for word in shared_sample_words:
        idx = g.word_to_idx[word]
        if idx not in swaps:
            continue
        pos = test_words.index(idx)
        sample.append({
            "word": word,
            "own": _token_detail(model, vocab, own_tokens[pos], own_vectors[pos], centroid, frequencies),
            "borrowed": _token_detail(model, vocab, borrowed_tokens[pos], borrowed_vectors[pos], centroid, frequencies),
            "own_probability": float(own_scores[pos]),
            "borrowed_probability": float(borrowed_scores[pos]),
            "score_delta": float(score_delta[pos]),
        })

    comparisons = {
        name: paired_summary(own_features[:, i], borrowed_features[:, i])
        for i, name in enumerate(FEATURE_NAMES)
    }
    return {
        **run_metadata(seed, config),
        "diagnostic": "definition_swap_read_only",
        "checkpoint": str(checkpoint), "split": str(split_path),
        "n_test_examples": len(test_words),
        "reference_statistics_scope": "train split only",
        "reconstruction_verified_against_saved_auc": True,
        "comparisons": comparisons,
        "score_delta_own_minus_borrowed": distribution_summary(score_delta),
        "score_delta_fraction_positive": float(np.mean(score_delta > 0)),
        "correlations_with_score_delta": correlations,
        "corruption_detector": neural_metrics,
        "scalar_feature_baseline": baseline_metrics,
        "scalar_feature_baseline_standardized_coefficients": dict(zip(
            FEATURE_NAMES,
            baseline.named_steps["logisticregression"].coef_[0].tolist(),
        )),
        "sample_before_after_pooling": sample,
    }


def run(config: dict, seeds: list[int], device: torch.device) -> list[dict]:
    g = build_graph(load_default_lexicon())
    vocab = build_text_vocab(list(g.entries.values()))
    test_sets = []
    for seed in seeds:
        split = load_word_split(g, Path(config["paths"]["splits_dir"]) / f"exp2_seed{seed}.json")
        test_sets.append({g.words[i] for i in split["test"]})
    shared = sorted(set.intersection(*test_sets))
    rng = random.Random(20240810)
    rng.shuffle(shared)
    shared_sample_words = tuple(sorted(shared[:20]))

    outputs = []
    output_dir = Path(config["diagnostics"]["results_dir"])
    for seed in seeds:
        result = diagnose_seed(g, vocab, config, seed, device, shared_sample_words)
        result["shared_sample_words"] = list(shared_sample_words)
        outputs.append(result)
        save_json_result(result, output_dir / f"definition_swap_seed{seed}.json")
    summary = {
        "seeds": seeds, "shared_sample_words": list(shared_sample_words),
        "per_seed": [{
            "seed": r["seed"],
            "corruption_detector": r["corruption_detector"],
            "scalar_feature_baseline": r["scalar_feature_baseline"],
            "score_delta_fraction_positive": r["score_delta_fraction_positive"],
            "correlations_with_score_delta": r["correlations_with_score_delta"],
        } for r in outputs],
    }
    save_json_result(summary, output_dir / "definition_swap_summary.json")
    return outputs

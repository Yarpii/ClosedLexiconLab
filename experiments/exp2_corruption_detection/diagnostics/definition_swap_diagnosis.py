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
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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
DELTA_FEATURE_NAMES = (
    "embedding_norm", "centroid_cosine_distance", "centroid_l2_distance",
    "length", "mean_token_frequency", "median_token_frequency",
)
DELTA_FEATURE_INDICES = tuple(FEATURE_NAMES.index(name) for name in DELTA_FEATURE_NAMES)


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
               stream: int, definition_pool: tuple[int, ...]) -> CorruptionGenerator:
    stream_seed = seed + stream * 1_000_000
    edges = induced_subgraph_edges(g, set(train_words))
    sampler = NegativeSampler(g, edges, g.edges, seed=stream_seed)
    return CorruptionGenerator(
        g, sampler, seed=stream_seed, definition_pool=definition_pool
    )


def reconstruct_test_corruptions(
    g: LexiconGraph, train_words: tuple[int, ...],
    test_words: tuple[int, ...], seed: int,
) -> dict[str, dict[int, tuple[str, ...]]]:
    """Replay the exact evaluation call order used by evaluate_corruption_detector."""
    generator = _generator(g, train_words, seed, stream=2, definition_pool=test_words)
    corruptions: dict[str, dict[int, tuple[str, ...]]] = {}
    for level in CORRUPTION_LEVELS:
        corruptions[level] = {}
        for word_idx in test_words:
            corruptions[level][word_idx] = generator.corrupt(word_idx, level)
    return corruptions


def reconstruct_test_swaps(g: LexiconGraph, train_words: tuple[int, ...],
                           test_words: tuple[int, ...], seed: int) -> dict[int, tuple[str, ...]]:
    return reconstruct_test_corruptions(g, train_words, test_words, seed)["definition_swap"]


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
            device: torch.device, normalize_definition: bool = False) -> np.ndarray:
    word_ids = torch.tensor(
        [vocab.token_to_idx[g.words[i]] for i in word_indices],
        dtype=torch.long, device=device,
    )
    padded, lengths = pad_token_batch(
        [vocab.encode(t) for t in token_lists], vocab.pad_idx, device=device
    )
    with torch.no_grad():
        if not normalize_definition:
            logits = model(word_ids, padded, lengths)
        else:
            word_repr = model.token_embedding(word_ids)
            definition_repr = F.normalize(
                model.encode_definition(padded, lengths), p=2, dim=-1
            )
            combined = torch.cat([
                word_repr, definition_repr, word_repr * definition_repr
            ], dim=-1)
            logits = model.classifier(combined).squeeze(-1)
        return torch.sigmoid(logits).cpu().numpy()


def normalized_inference_rescore(
    model: CorruptionDetector,
    vocab: TextVocab,
    g: LexiconGraph,
    train_words: tuple[int, ...],
    test_words: tuple[int, ...],
    seed: int,
    device: torch.device,
    saved_results: dict,
) -> tuple[dict, dict[str, dict[int, tuple[str, ...]]]]:
    """Compare frozen-head inference with and without unit-normalized def vectors."""
    own_tokens = [g.entries[g.words[i]].tokens for i in test_words]
    corruptions = reconstruct_test_corruptions(g, train_words, test_words, seed)
    own_raw = _scores(model, vocab, test_words, own_tokens, g, device)
    own_normalized = _scores(
        model, vocab, test_words, own_tokens, g, device, normalize_definition=True
    )
    levels = {}
    for level in CORRUPTION_LEVELS:
        corrupted_tokens = [corruptions[level][i] for i in test_words]
        corrupted_raw = _scores(model, vocab, test_words, corrupted_tokens, g, device)
        corrupted_normalized = _scores(
            model, vocab, test_words, corrupted_tokens, g, device,
            normalize_definition=True,
        )
        labels = [1] * len(test_words) + [0] * len(test_words)
        raw_metrics = binary_classification_metrics(
            np.concatenate([own_raw, corrupted_raw]), labels
        ).to_dict()
        normalized_metrics = binary_classification_metrics(
            np.concatenate([own_normalized, corrupted_normalized]), labels
        ).to_dict()
        expected = saved_results[level]["classification"]
        if not math.isclose(raw_metrics["roc_auc"], expected["roc_auc"], abs_tol=1e-6):
            raise RuntimeError(f"reconstructed {level} examples do not match saved evaluation")
        levels[level] = {
            "original": raw_metrics,
            "l2_normalized_inference": normalized_metrics,
            "roc_auc_change": normalized_metrics["roc_auc"] - raw_metrics["roc_auc"],
            "pr_auc_change": normalized_metrics["pr_auc"] - raw_metrics["pr_auc"],
        }
    return {
        "intervention": "L2-normalize mean-pooled definition vector before frozen classifier head",
        "inference_only": True,
        "all_original_examples_verified_against_saved_results": True,
        "levels": levels,
    }, corruptions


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


def fit_paired_delta_baseline(
    train_own_features: np.ndarray,
    train_borrowed_features: np.ndarray,
    train_own_scores: np.ndarray,
    train_borrowed_scores: np.ndarray,
    test_own_features: np.ndarray,
    test_borrowed_features: np.ndarray,
    test_own_scores: np.ndarray,
    test_borrowed_scores: np.ndarray,
    seed: int,
) -> dict:
    """Fit scalar deltas to the frozen detector's pairwise preference.

    Every pair is represented in both orientations.  This is required to compute a
    meaningful ground-truth ROC-AUC: in the original orientation ``own`` is always
    correct, so the ground-truth label would otherwise contain only one class.
    """
    train_delta = (train_borrowed_features - train_own_features)[:, DELTA_FEATURE_INDICES]
    test_delta = (test_borrowed_features - test_own_features)[:, DELTA_FEATURE_INDICES]
    train_prefers_own = (train_own_scores > train_borrowed_scores).astype(int)
    test_prefers_own = (test_own_scores > test_borrowed_scores).astype(int)

    x_train = np.vstack([train_delta, -train_delta])
    y_train = np.concatenate([train_prefers_own, 1 - train_prefers_own])
    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(random_state=seed, max_iter=1000),  # default C; no tuning
    )
    baseline.fit(x_train, y_train)

    # Probability that the first member of the original pair (own) is preferred.
    own_preference_probability = baseline.predict_proba(test_delta)[:, 1]
    detector_metrics = binary_classification_metrics(
        own_preference_probability, test_prefers_own
    ).to_dict()
    detector_accuracy = float(accuracy_score(
        test_prefers_own, own_preference_probability >= 0.5
    ))

    # Symmetric orientation makes ground-truth ROC-AUC defined without inventing
    # negatives: own is correct for delta, borrowed is correct for -delta.
    symmetric_scores = np.concatenate([
        own_preference_probability,
        baseline.predict_proba(-test_delta)[:, 1],
    ])
    ground_truth_labels = np.asarray([1] * len(test_delta) + [0] * len(test_delta))
    ground_truth_metrics = binary_classification_metrics(
        symmetric_scores, ground_truth_labels
    ).to_dict()
    ground_truth_accuracy = float(accuracy_score(
        ground_truth_labels, symmetric_scores >= 0.5
    ))
    return {
        "task": "replicate frozen detector pairwise preference from scalar deltas",
        "orientation": "symmetric delta and -delta; original-pair accuracy also reported",
        "regularization": "sklearn LogisticRegression default C=1.0; no tuning",
        "feature_order": list(DELTA_FEATURE_NAMES),
        "standardized_coefficients": dict(zip(
            DELTA_FEATURE_NAMES,
            baseline.named_steps["logisticregression"].coef_[0].tolist(),
        )),
        "against_detector_preference": {
            **detector_metrics, "accuracy": detector_accuracy,
        },
        "against_ground_truth": {
            **ground_truth_metrics, "accuracy": ground_truth_accuracy,
        },
        "detector_prefers_own_fraction": float(np.mean(test_prefers_own)),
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
    saved_seed_results = json.loads(
        (Path(config["paths"]["results_dir"]) / f"exp2_seed{seed}.json").read_text(encoding="utf-8")
    )["results"]
    normalized_rescore, all_corruptions = normalized_inference_rescore(
        model, vocab, g, split["train"], test_words, seed, device, saved_seed_results
    )
    swaps = all_corruptions["definition_swap"]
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
    expected = saved_seed_results["definition_swap"]["classification"]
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
    train_own_scores = _scores(model, vocab, split["train"], train_tokens, g, device)
    train_borrowed_scores = _scores(
        model, vocab, split["train"], train_borrowed_tokens, g, device
    )
    baseline = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, max_iter=1000))
    baseline.fit(
        np.vstack([train_own_features, train_borrowed_features]),
        np.asarray([1] * len(train_own_features) + [0] * len(train_borrowed_features)),
    )
    baseline_scores = baseline.predict_proba(np.vstack([own_features, borrowed_features]))[:, 1]
    baseline_metrics = binary_classification_metrics(
        baseline_scores, [1] * len(test_words) + [0] * len(test_words)
    ).to_dict()
    paired_delta_baseline = fit_paired_delta_baseline(
        train_own_features, train_borrowed_features,
        train_own_scores, train_borrowed_scores,
        own_features, borrowed_features, own_scores, borrowed_scores, seed,
    )

    # Repeat the paired control on exactly the same definitions after applying the
    # intervention to their vectors and frozen-head scores.
    normalized_train_vectors = train_vectors / np.clip(
        np.linalg.norm(train_vectors, axis=1, keepdims=True), 1e-12, None
    )
    normalized_train_borrowed_vectors = train_borrowed_vectors / np.clip(
        np.linalg.norm(train_borrowed_vectors, axis=1, keepdims=True), 1e-12, None
    )
    normalized_own_vectors = own_vectors / np.clip(
        np.linalg.norm(own_vectors, axis=1, keepdims=True), 1e-12, None
    )
    normalized_borrowed_vectors = borrowed_vectors / np.clip(
        np.linalg.norm(borrowed_vectors, axis=1, keepdims=True), 1e-12, None
    )
    normalized_centroid = compute_centroid(normalized_train_vectors)
    normalized_train_own_features = np.vstack([
        scalar_features(t, v, normalized_centroid, frequencies)
        for t, v in zip(train_tokens, normalized_train_vectors)
    ])
    normalized_train_borrowed_features = np.vstack([
        scalar_features(t, v, normalized_centroid, frequencies)
        for t, v in zip(train_borrowed_tokens, normalized_train_borrowed_vectors)
    ])
    normalized_own_features = np.vstack([
        scalar_features(t, v, normalized_centroid, frequencies)
        for t, v in zip(own_tokens, normalized_own_vectors)
    ])
    normalized_borrowed_features = np.vstack([
        scalar_features(t, v, normalized_centroid, frequencies)
        for t, v in zip(borrowed_tokens, normalized_borrowed_vectors)
    ])
    normalized_train_own_scores = _scores(
        model, vocab, split["train"], train_tokens, g, device, normalize_definition=True
    )
    normalized_train_borrowed_scores = _scores(
        model, vocab, split["train"], train_borrowed_tokens, g, device,
        normalize_definition=True,
    )
    normalized_own_scores = _scores(
        model, vocab, test_words, own_tokens, g, device, normalize_definition=True
    )
    normalized_borrowed_scores = _scores(
        model, vocab, test_words, borrowed_tokens, g, device,
        normalize_definition=True,
    )
    normalized_paired_delta_baseline = fit_paired_delta_baseline(
        normalized_train_own_features, normalized_train_borrowed_features,
        normalized_train_own_scores, normalized_train_borrowed_scores,
        normalized_own_features, normalized_borrowed_features,
        normalized_own_scores, normalized_borrowed_scores, seed,
    )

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
        "paired_delta_baseline": paired_delta_baseline,
        "normalized_inference_rescore": normalized_rescore,
        "normalized_paired_delta_baseline": normalized_paired_delta_baseline,
        "per_example_scalar_features": [
            {
                "word": g.words[idx],
                "own": dict(zip(FEATURE_NAMES, own_features[pos].tolist())),
                "borrowed": dict(zip(FEATURE_NAMES, borrowed_features[pos].tolist())),
                "borrowed_minus_own": dict(zip(FEATURE_NAMES, deltas[pos].tolist())),
                "own_probability": float(own_scores[pos]),
                "borrowed_probability": float(borrowed_scores[pos]),
                "detector_prefers_own": bool(score_delta[pos] > 0),
            }
            for pos, idx in enumerate(test_words)
        ],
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
            "paired_delta_baseline": r["paired_delta_baseline"],
            "normalized_inference_rescore": r["normalized_inference_rescore"],
            "normalized_paired_delta_baseline": r["normalized_paired_delta_baseline"],
            "score_delta_fraction_positive": r["score_delta_fraction_positive"],
            "correlations_with_score_delta": r["correlations_with_score_delta"],
        } for r in outputs],
    }
    save_json_result(summary, output_dir / "definition_swap_summary.json")
    return outputs

"""End-to-end stages: prepare -> block -> featurize -> match -> cluster -> evaluate."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .blocking import BlockingReport, blocking_report, candidate_pairs, true_pairs
from .cluster import clusters
from .evaluate import Scores, cluster_pairs, score_pairs
from .features import feature_matrix
from .matcher import Matcher, best_threshold, train
from .prepared import Prepared, prepare_all
from .records import Record

VALIDATION_SHARE = 0.25


@dataclass(frozen=True)
class Resolution:
    groups: list[list[str]]
    blocking: BlockingReport
    seconds: float


def _labelled_pairs(records: dict[str, Prepared]) -> tuple[list[tuple[str, str]], np.ndarray]:
    pairs = sorted(candidate_pairs(records))
    truth = true_pairs(records)
    labels = np.array([pair in truth for pair in pairs])
    return pairs, labels


def fit(records: list[Record], seed: int = 0) -> Matcher:
    """Train on labelled records, then tune the threshold on a held-out slice of pairs."""
    prepared = prepare_all(records)
    pairs, labels = _labelled_pairs(prepared)
    features = feature_matrix(prepared, pairs)
    order = np.random.default_rng(seed).permutation(len(pairs))
    cut = int(len(order) * (1 - VALIDATION_SHARE))
    train_idx, val_idx = order[:cut], order[cut:]
    matcher = train(features[train_idx], labels[train_idx])
    threshold = best_threshold(matcher.probabilities(features[val_idx]), labels[val_idx])
    return matcher.with_threshold(threshold)


def resolve(records: list[Record], matcher: Matcher) -> Resolution:
    started = time.perf_counter()
    prepared = prepare_all(records)
    pairs = sorted(candidate_pairs(prepared))
    probabilities = matcher.probabilities(feature_matrix(prepared, pairs))
    accepted = [
        (float(prob), a, b)
        for (a, b), prob in zip(pairs, probabilities)
        if prob >= matcher.threshold
    ]
    phones = {record_id: record.phone for record_id, record in prepared.items()}
    groups = clusters(phones, accepted)
    report = blocking_report(prepared, set(pairs))
    return Resolution(groups, report, time.perf_counter() - started)


def evaluate(records: list[Record], groups: list[list[str]]) -> Scores:
    return score_pairs(cluster_pairs(groups), true_pairs(prepare_all(records)))

"""Pairwise precision / recall / F1 of predicted clusters against ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .blocking import Pair, ordered


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int


def cluster_pairs(groups: list[list[str]]) -> set[Pair]:
    return {ordered(a, b) for g in groups for a, b in combinations(g, 2)}


def score_pairs(predicted: set[Pair], truth: set[Pair]) -> Scores:
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Scores(precision, recall, f1, tp, fp, fn)

"""Pair classifier: logistic regression trained on labelled candidate pairs.

The trained model is saved as plain JSON (weights, bias, threshold) rather than pickle:
loading a pickle can run arbitrary code, and JSON keeps the model readable and diffable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .features import FEATURE_NAMES

DEFAULT_THRESHOLD = 0.5
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)


@dataclass(frozen=True)
class Matcher:
    weights: tuple[float, ...]
    bias: float
    threshold: float = DEFAULT_THRESHOLD

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        if features.size == 0:
            return np.empty(0)
        logits = features @ np.asarray(self.weights) + self.bias
        return 1.0 / (1.0 + np.exp(-logits))

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.probabilities(features) >= self.threshold

    def with_threshold(self, threshold: float) -> Matcher:
        return Matcher(self.weights, self.bias, threshold)

    def explain(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.weights))

    def save(self, path: Path) -> None:
        payload = {
            "features": list(FEATURE_NAMES),
            "weights": list(self.weights),
            "bias": self.bias,
            "threshold": self.threshold,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Matcher:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if tuple(payload["features"]) != FEATURE_NAMES:
            raise ValueError("model was trained on a different feature set; retrain it")
        return cls(
            tuple(float(w) for w in payload["weights"]),
            float(payload["bias"]),
            float(payload["threshold"]),
        )


def train(features: np.ndarray, labels: np.ndarray) -> Matcher:
    if len(set(labels.tolist())) < 2:
        raise ValueError("training data needs both matching and non-matching pairs")
    # After blocking, non-matches still far outnumber matches. Balanced class weights
    # stop the model from learning "always say no".
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(features, labels)
    return Matcher(tuple(float(w) for w in model.coef_[0]), float(model.intercept_[0]))


def best_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Threshold that maximises pair F1 on held-out data."""
    best, best_f1 = DEFAULT_THRESHOLD, -1.0
    for threshold in THRESHOLD_GRID:
        predicted = probabilities >= threshold
        tp = int(np.sum(predicted & labels))
        fp = int(np.sum(predicted & ~labels))
        fn = int(np.sum(~predicted & labels))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best, best_f1 = float(threshold), f1
    return best

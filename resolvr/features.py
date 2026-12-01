"""Pair features: one numeric vector per candidate pair, fed to the matcher."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .prepared import Prepared
from .similarity import exact, jaro_winkler, ngram_similarity, token_jaccard


def _both(a: str, b: str, score: Callable[[str, str], float]) -> float:
    """Score only when both sides have a value; missing data is its own feature."""
    return score(a, b) if a and b else 0.0


FEATURES: dict[str, Callable[[Prepared, Prepared], float]] = {
    "core_jaro_winkler": lambda a, b: jaro_winkler(a.core, b.core),
    "core_trigram": lambda a, b: ngram_similarity(a.core, b.core),
    "name_token_jaccard": lambda a, b: token_jaccard(a.name, b.name),
    "address_trigram": lambda a, b: _both(a.address, b.address, ngram_similarity),
    "city_equal": lambda a, b: _both(a.city, b.city, exact),
    "phone_equal": lambda a, b: _both(a.phone, b.phone, exact),
    "address_missing": lambda a, b: float(not (a.address and b.address)),
    "phone_missing": lambda a, b: float(not (a.phone and b.phone)),
}
FEATURE_NAMES = tuple(FEATURES)


def pair_features(a: Prepared, b: Prepared) -> list[float]:
    return [fn(a, b) for fn in FEATURES.values()]


def feature_matrix(records: dict[str, Prepared], pairs: list[tuple[str, str]]) -> np.ndarray:
    if not pairs:
        return np.empty((0, len(FEATURES)))
    return np.array([pair_features(records[a], records[b]) for a, b in pairs])

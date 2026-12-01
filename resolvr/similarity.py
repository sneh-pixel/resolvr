"""String similarity measures, all returning a score in [0, 1]."""

from __future__ import annotations


def jaro(a: str, b: str) -> float:
    if a == b:
        return 1.0 if a else 0.0
    if not a or not b:
        return 0.0
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    a_flags = [False] * len(a)
    b_flags = [False] * len(b)
    matches = 0
    for i, ch in enumerate(a):
        lo, hi = max(0, i - window), min(i + window + 1, len(b))
        for j in range(lo, hi):
            if not b_flags[j] and b[j] == ch:
                a_flags[i] = b_flags[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    a_matched = [ch for ch, hit in zip(a, a_flags) if hit]
    b_matched = [ch for ch, hit in zip(b, b_flags) if hit]
    transpositions = sum(x != y for x, y in zip(a_matched, b_matched)) / 2
    return (matches / len(a) + matches / len(b) + (matches - transpositions) / matches) / 3


def jaro_winkler(a: str, b: str, prefix_weight: float = 0.1) -> float:
    """Jaro boosted by a shared prefix of up to 4 chars; good for short names with typos."""
    base = jaro(a, b)
    prefix = 0
    for x, y in zip(a[:4], b[:4]):
        if x != y:
            break
        prefix += 1
    return base + prefix * prefix_weight * (1 - base)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def char_ngrams(text: str, n: int = 3) -> set[str]:
    padded = f" {text} "
    return {padded[i : i + n] for i in range(max(len(padded) - n + 1, 1))}


def ngram_similarity(a: str, b: str, n: int = 3) -> float:
    """Jaccard over character trigrams: robust to typos and word order."""
    if not a or not b:
        return 0.0
    return jaccard(char_ngrams(a, n), char_ngrams(b, n))


def token_jaccard(a: str, b: str) -> float:
    return jaccard(set(a.split()), set(b.split()))


def exact(a: str, b: str) -> float:
    return 1.0 if a and a == b else 0.0

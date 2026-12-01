"""Blocking: pick candidate pairs cheaply instead of comparing all n*(n-1)/2 pairs.

Each record gets a few keys (core-name tokens, a name prefix, its phone). Two records
become a candidate pair when they share at least one key. Keys shared by too many
records (e.g. "traders", "industries") carry little signal and would blow up the pair
count, so blocks above max_block_size are skipped.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise

from .prepared import Prepared

Pair = tuple[str, str]
DEFAULT_MAX_BLOCK_SIZE = 50
PREFIX_LENGTH = 4
PHONE_LENGTH = 10


def blocking_keys(record: Prepared) -> set[str]:
    words = record.core.split()
    keys = {f"tok:{tok}" for tok in words if len(tok) > 2}
    # Adjacent word pairs stay specific even when each word alone is common
    # ("sharma" and "traders" are huge blocks, "sharma traders" is small).
    keys.update(f"bi:{a} {b}" for a, b in pairwise(words))
    # Sorted initials survive a typo in any one word.
    if len(words) >= 2:
        keys.add("ini:" + "".join(sorted(w[0] for w in words)) + f":{record.city}")
    compact = record.core.replace(" ", "")
    if compact:
        keys.add(f"pre:{compact[:PREFIX_LENGTH]}")
    if len(record.phone) == PHONE_LENGTH:
        keys.add(f"phone:{record.phone}")
    return keys


def ordered(a: str, b: str) -> Pair:
    return (a, b) if a < b else (b, a)


def candidate_pairs(
    records: dict[str, Prepared], max_block_size: int = DEFAULT_MAX_BLOCK_SIZE
) -> set[Pair]:
    index: dict[str, list[str]] = defaultdict(list)
    for record_id, record in records.items():
        for key in blocking_keys(record):
            index[key].append(record_id)
    pairs: set[Pair] = set()
    for members in index.values():
        if 2 <= len(members) <= max_block_size:
            pairs.update(ordered(a, b) for a, b in combinations(members, 2))
    return pairs


def true_pairs(records: dict[str, Prepared]) -> set[Pair]:
    by_entity: dict[str, list[str]] = defaultdict(list)
    for record_id, record in records.items():
        if record.entity_id:
            by_entity[record.entity_id].append(record_id)
    return {ordered(a, b) for ids in by_entity.values() for a, b in combinations(ids, 2)}


@dataclass(frozen=True)
class BlockingReport:
    candidates: int
    total_pairs: int
    reduction_ratio: float  # share of all pairs we never had to score
    pair_completeness: float  # share of true matches that survived blocking


def blocking_report(records: dict[str, Prepared], candidates: set[Pair]) -> BlockingReport:
    n = len(records)
    total = n * (n - 1) // 2
    truth = true_pairs(records)
    completeness = len(truth & candidates) / len(truth) if truth else 1.0
    reduction = 1 - len(candidates) / total if total else 0.0
    return BlockingReport(len(candidates), total, reduction, completeness)

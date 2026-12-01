"""Turn matched pairs into entities with union-find (disjoint set union).

Plain union-find is transitive: if A~B and B~C then A, B, C become one entity even
when A and C are clearly different businesses. To limit that chaining we
1. merge the most confident pairs first, and
2. refuse a merge that would put two different phone numbers in one cluster
   (a "cannot-link" constraint).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping


class UnionFind:
    """Path compression + union by size: near-constant amortised time per operation.

    Each root also carries the set of phone numbers seen in its cluster.
    """

    def __init__(self, phones: Mapping[str, str]) -> None:
        self._parent = {item: item for item in phones}
        self._size = {item: 1 for item in phones}
        self._phones = {item: frozenset({p}) if p else frozenset() for item, p in phones.items()}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # point every node on the path at the root
            self._parent[item], item = root, self._parent[item]
        return root

    def conflicts(self, a: str, b: str) -> bool:
        phones_a, phones_b = self._phones[self.find(a)], self._phones[self.find(b)]
        return bool(phones_a and phones_b and phones_a.isdisjoint(phones_b))

    def union(self, a: str, b: str) -> bool:
        """Merge the clusters of a and b. Returns False if blocked by a conflict."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return True
        if self.conflicts(root_a, root_b):
            return False
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]
        self._phones[root_a] = self._phones[root_a] | self._phones.pop(root_b)
        return True


def clusters(
    phones: Mapping[str, str], scored_matches: Iterable[tuple[float, str, str]]
) -> list[list[str]]:
    """Group record ids. phones maps record_id -> normalized phone ('' if unknown);
    scored_matches are (probability, id_a, id_b) for pairs the matcher accepted."""
    forest = UnionFind(phones)
    for _, a, b in sorted(scored_matches, reverse=True):
        forest.union(a, b)
    groups: dict[str, list[str]] = defaultdict(list)
    for record_id in phones:
        groups[forest.find(record_id)].append(record_id)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])

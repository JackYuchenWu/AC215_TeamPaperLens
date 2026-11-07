"""Duplicate detection with 64-bit perceptual hashes."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def hamming(a: np.ndarray, b: np.ndarray | int) -> np.ndarray:
    x = np.bitwise_xor(a.astype(np.uint64), np.uint64(b) if isinstance(b, int) else b.astype(np.uint64))
    out = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(0, 64, 8):
        out += _POP8[((x >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.uint8)]
    return out


def near_duplicate_groups(hashes: list[int], max_distance: int) -> list[int]:
    """Group indices whose perceptual hashes differ in at most ``max_distance`` bits.

    Exact all-pairs comparison, vectorised: fine for a few thousand images (BD-Food33).
    Returns the group id (smallest member index) of every item.
    """
    n = len(hashes)
    uf = UnionFind(n)
    if n:
        arr = np.array(hashes, dtype=np.uint64)
        for i in range(n - 1):
            d = hamming(arr[i + 1:], int(arr[i]))
            for j in np.nonzero(d <= max_distance)[0]:
                uf.union(i, i + 1 + int(j))
    return [uf.find(i) for i in range(n)]


def exact_groups(hashes: list[int]) -> list[int]:
    """Group indices with identical perceptual hashes (cheap; used for the ~90k CNFOOD images)."""
    first: dict[int, int] = {}
    return [first.setdefault(h, i) for i, h in enumerate(hashes)]


def members(groups: list[int]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        out[g].append(i)
    return out

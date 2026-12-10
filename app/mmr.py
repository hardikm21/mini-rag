"""Maximal Marginal Relevance.

Picks k items that are relevant to the query but not redundant with each other:
    score(d) = lambda * sim(q, d) - (1 - lambda) * max_{s in selected} sim(d, s)
"""
from __future__ import annotations

import numpy as np


def mmr(query_vec: np.ndarray, cand_vecs: np.ndarray, k: int, lam: float) -> list[int]:
    if len(cand_vecs) == 0 or k <= 0:
        return []
    q = query_vec / (np.linalg.norm(query_vec) or 1.0)
    c = cand_vecs / np.clip(np.linalg.norm(cand_vecs, axis=1, keepdims=True), 1e-12, None)

    relevance = c @ q
    pairwise = c @ c.T

    selected: list[int] = [int(np.argmax(relevance))]
    remaining = set(range(len(c))) - set(selected)
    while remaining and len(selected) < k:
        rem = np.fromiter(remaining, dtype=int)
        redundancy = pairwise[np.ix_(rem, selected)].max(axis=1)
        scores = lam * relevance[rem] - (1 - lam) * redundancy
        best = int(rem[np.argmax(scores)])
        selected.append(best)
        remaining.remove(best)
    return selected

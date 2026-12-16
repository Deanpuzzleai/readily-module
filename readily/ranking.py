"""Rank fusion and fair interleaving for project retrieval."""

from collections import Counter, defaultdict
from itertools import zip_longest


def fuse(lists, limit=8):
    """RRF over distinct query rankings. Keep secondary policies in view."""
    score = defaultdict(float)
    for ranking in dict.fromkeys(tuple(dict.fromkeys(map(tuple, ls))) for ls in lists):
        for rank, key in enumerate(ranking, 1):
            score[key] += 1 / (10 + rank)
    ordered = sorted(score, key=score.get, reverse=True)
    chosen = []
    counts = Counter()
    for key in ordered:
        if counts[key[0]] < 3:
            chosen.append(key)
            counts[key[0]] += 1
    return (chosen + [k for k in ordered if k not in chosen])[:limit]


def weave(lists):
    """Share the candidate budget between facets, even on long requirements."""
    return list(
        dict.fromkeys(tuple(p) for row in zip_longest(*lists) for p in row if p is not None)
    )

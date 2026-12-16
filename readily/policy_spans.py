"""Assemble policy citations only from verified document coordinates."""

from math import sqrt

from .lexical import lexical_terms
from .passages import _HEADER


def passage(p, span, role="lead", checks=()):
    """No model-supplied text, location or identifier is returned as a quote."""
    a, b = span["start"], span["end"]
    identity = f"{p['document']}.{p['page']}.{a}.{b}"
    if (
        p["role"] != "policy"
        or span["id"] != identity
        or not 0 <= a < b <= len(p["text"])
        or p["text"][a:b] != span["text"]
    ):
        raise ValueError("Unverified policy span")
    return {
        **{k: p[k] for k in ("code", "document", "page", "title", "revised", "total_pages")},
        "id": identity,
        "start": a,
        "end": b,
        "quote": span["text"],
        "role": role,
        "checks": list(checks),
    }


def ranked_spans(p, terms):
    """Prioritize matching clauses with local context. Ignore repeated page furniture."""
    header = _HEADER.match(p["text"])
    spans = [s for s in p["spans"] if (not header or s["end"] > header.end()) and s["text"].strip()]

    def score(i):
        text = spans[i]["text"]
        words = set(lexical_terms(text))
        return sum(1 + (" " in w) + w.isnumeric() for w in words & terms) / sqrt(12 + len(words))

    order = sorted(range(len(spans)), key=score, reverse=True)
    if not order:
        return []
    top = order[0]
    priority = [top, *order[1:2], top - 1, top + 1, *order[2:]]
    return [spans[i] for i in dict.fromkeys(priority) if 0 <= i < len(spans)]

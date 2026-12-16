"""Bounded, local policy reads. All returned coordinates point into the original page."""

import re
from collections import Counter
from itertools import zip_longest
from math import log

from .passages import _HEADER
from .project_index import (
    _CONTINUATION,
    _already_shown,
    _analyst_hits,
    match_terms,
    page,
)


def previews(item, ranked, hidden):
    """Select short verbatim search hints. Only opened passages get citation IDs."""
    if not hidden:
        return []
    query = item["question"] + " " + " ".join(c["text"] for c in item["checks"])
    freq = Counter(w for row in ranked for w in set(match_terms(row["quote"])))
    weights = {w: 1 + log((len(ranked) + 1) / (freq[w] + 1)) for w in match_terms(query)}

    def fragment(text):
        words = text.split()
        windows = (" ".join(words[i : i + 23])[:155] for i in range(0, max(1, len(words) - 17), 6))
        return max(
            windows,
            key=lambda s: sum(weights.get(w, 0) for w in sorted(set(match_terms(s)))),
        )

    return [
        [number, row["code"], row["page"], fragment(row["quote"])] for number, row in hidden.items()
    ]


def _observed(pool, number):
    if type(number) is not int or not 1 <= number <= len(pool):
        raise ValueError("Expected an observed passage ID")
    return pool[number - 1]


def _variants(phrase, terms):
    # Search hints only. Never change the source, assume codes are equivalent,
    # strip zeros from decimal values, or search for a bare guessed abbreviation.
    variants = [m[1] for m in re.finditer(r"(?<![\w.-])0([1-9]\d{2,6})(?![\w.-])", phrase)]
    for term in terms:
        if re.fullmatch("[a-z]{6,} [a-z]{3,}", term):
            word, neighbor = term.split()
            variants.append(f"{word[:3]} {neighbor}")
    return list(dict.fromkeys(variants))[:8]


def _locations(db, terms, doc):
    if not terms:
        return []
    expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
    rows = db.execute(
        "SELECT doc,page FROM terms WHERE terms MATCH ? AND (? IS NULL OR doc=?) "
        "ORDER BY bm25(terms,0.5,1),rowid LIMIT 48",
        (expr, doc, doc),
    )
    return list(dict.fromkeys((d, n) for d, n in rows))[:24]


_OUTLINE = r"(?:\d+|[a-z]|[ivx]+)"
_MARKER = re.compile(r"(?:" + _OUTLINE + r"[.)]|[»▪•])", re.I)
_ITEM = re.compile(r"(?:^|\n)" + _MARKER.pattern + r"\s+", re.I)
_TRAILING = re.compile(r"\n[ \t]*(" + _OUTLINE + r"\.)$", re.I)


def _units(p, *, lists=False, continuations=False):
    """Keep detached labels and split parenthetical table cells with their text."""
    raw = p["text"]
    header = _HEADER.match(raw)
    floor = header.end() if header else 0
    units = []
    label = None
    for span in p["spans"]:
        a, b = max(floor, span["start"]), span["end"]
        if a >= b:
            continue
        if _MARKER.fullmatch(raw[a:b]):
            if label is None:
                label = a
            continue
        if label is not None:
            a, label = label, None
        # A sentence break can fall just after the next item's label.
        if trailing := _TRAILING.search(raw, a, b):
            b, label = trailing.start(), trailing.start(1)
        if units:
            start, end = units[-1]
            previous = raw[start:end]
            if b - start <= 900 and (
                previous.endswith(":")
                or previous.count("(") > previous.count(")")
                or (continuations and _CONTINUATION.match(raw[a:b]))
                or (lists and b - start <= 650 and _ITEM.search(previous) and _ITEM.match(raw[a:b]))
            ):
                units[-1] = (start, b)
                continue
        units.append((a, b))
    return units


def search(db, pool, phrase, within):
    """Search the eligible project index or one already observed policy."""
    if not isinstance(phrase, str) or not 3 <= len(phrase.strip()) <= 180:
        raise ValueError("Expected a short search phrase")
    doc = None if type(within) is int and within == 0 else _observed(pool, within)["document"]
    terms = match_terms(phrase)
    exact = _locations(db, terms, doc)
    # A known literal numeric identifier wins over every alternate spelling.
    hints = [] if exact and phrase.strip().isdigit() else _variants(phrase, terms)
    extra = _locations(db, hints, doc)
    # Reserve room for alternate wording even when the literal term is frequent.
    locations = exact[:2] + extra[:2] + exact[2:] + extra[2:]
    words = terms + hints + [word for hint in hints for word in hint.split()]
    hits = _analyst_hits(
        db,
        locations[:24],
        words,
        6,
        (e["id"] for e in pool),
        units=lambda p: _units(p, continuations=True),
    )
    return [hit["id"] for hit in hits]


def _neighbors(spans):
    size = 0
    for d, n, a, b in spans:
        if size and size + b - a > 1200:
            break
        size += b - a
        yield f"{d}.{n}.{a}.{b}"


def read_context(db, pool, passage_id):
    """Expand on demand around a known passage, preserving page-local citation IDs."""
    anchor = _observed(pool, passage_id)
    doc, n = anchor["document"], anchor["page"]
    before, after = [], []
    for number in range(max(1, n - 1), min(n + 1, anchor["total_pages"]) + 1):
        p = page(db, (doc, number))
        ranges = sorted(
            (e["start"], e["end"]) for e in pool if e["document"] == doc and e["page"] == number
        )
        for a, b in _units(p, lists=True):
            if _already_shown(p["text"], a, b, ranges):
                continue
            side = before if (number, a) < (n, anchor["start"]) else after
            side.append((doc, number, a, b))
    # Interleave to keep both sides available under the caller's text budget.
    return [
        identity
        for pair in zip_longest(_neighbors(reversed(before[-3:])), _neighbors(after[:3]))
        for identity in pair
        if identity is not None
    ]

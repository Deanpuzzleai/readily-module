"""Generic search normalization and term selection, independent of query rewrites."""

import re
from itertools import pairwise

_INTRO = re.compile(
    r"^does (?:your |the )?p\s*&\s*p\s+(?:further )?"
    r"(?:state|include|acknowledge)\s+(?:that\s+)?",
    re.I,
)
_DASHES = str.maketrans(dict.fromkeys("\x02‐‑‒–—", "-"))
_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUES = {word: str(i) for i, word in enumerate(_SMALL)}
_VALUES.update(
    {
        ten + ("-" + _SMALL[j] if j else ""): str(i * 10 + j)
        for i, ten in enumerate(_TENS, 2)
        for j in range(10)
    }
)
_DURATION = re.compile(
    r"(?<![.\d])\b(?P<n>\d+|" + "|".join(_VALUES).replace("-", "[- ]") + r")"
    r"(?:\s*\((?P<repeat>\d+)\))?[- ]+"
    r"(?P<units>(?:(?:business|calendar|working)[- ])?"
    r"(?:minute|hour|day|week|month|year)s?)\b(?![- ](?:old|of age)\b)",
    re.I,
)
_STOP = set(
    """
    a an and are as at be been being by does do did each existing for from further
    has have he her his how if in include includes is it its of on or other p per
    s she such than that the their them these they this to under upon was were
    what when where which who will with would near you your ll
""".split()
)
_TERM = re.compile(r"[a-z]{2,3}\.\d{4}[a-z]?\b|\d{2}-\d{3}\b|[a-z0-9]+(?:-[a-z0-9]+)*")


def _duration(match: re.Match, *, broaden: bool = False) -> str:
    word = match["n"].lower().replace(" ", "-")
    number = _VALUES.get(word, word)
    if match["repeat"] and match["repeat"] != number:
        return match[0]  # Preserve both possible values on a transcription mismatch.
    unit = match["units"].replace("-", " ")
    return unit if broaden else f"{number} {unit}"


def normalize_lexical(text: str) -> str:
    """Normalize search copies of both index and query text, never citation text."""
    compact = " ".join(text.translate(_DASHES).split())
    compact = re.sub(r"\bp\s*&\s*ps?\b", " ", compact, flags=re.I)
    compact = re.sub(r"\b(?:can['’]t|cannot)\b", "can not", compact, flags=re.I)
    compact = re.sub(r"n['’]t\b", " not", compact, flags=re.I)
    return _DURATION.sub(_duration, compact)


def lexical_terms(text: str) -> list[str]:
    """Return bounded terms for the caller to double-quote in a bound FTS5 MATCH."""
    clean = normalize_lexical(_INTRO.sub("", " ".join(text.split()))).lower()
    tokens = list(_TERM.finditer(clean))
    terms = dict.fromkeys(m[0] for m in tokens if m[0] not in _STOP and len(m[0]) <= 64)
    # An exact phrase match should outrank disconnected words.
    # Keep individual words too, so a change of wording can't eliminate a hit.
    for a, b in pairwise(tokens):
        if len(terms) >= 48:
            break
        if a[0] in terms and b[0] in terms and clean[a.end() : b.start()] == " ":
            phrase = f"{a[0]} {b[0]}"
            if len(phrase) <= 64:
                terms[phrase] = None
    return list(terms)[:48]

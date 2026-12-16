"""Resolve cross-referenced lists from the cited regulatory pages only.

Regulatory text guides the investigation. It never enters the searchable policy
index. If the source is ambiguous, keep the original check and expose the gap.
"""

import re

from .lexical import lexical_terms

_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_LIST = re.compile(
    r"\b(?:(\d{1,2}|" + "|".join(_NUMBERS[1:]) + r")\s+)?(?:listed|enumerated)\b"
    r"|\b(\d{1,2}|"
    + "|".join(_NUMBERS[1:])
    + r")\s+(?:items?|elements?|conditions?|requirements?)\s+(?:in|on|from)\b",
    re.I,
)
_MARK = re.compile(r"^(?:\((\d{1,2})\)|(\d{1,2})[.)])(?=\s|$)\s*(.*)$")
_HEADER = re.compile(r"^(?:APL\s+\d{2}-\d{3}|Page \d+(?: of \d+)?)$", re.I)
_SECTION = re.compile(r"^(?:[A-Z]|[IVX]{2,})[.]\s+[A-Z]")
_FOOTNOTE = re.compile(
    r"^\d{1,3}\s+(?:Title\s+\d+|\d+\s+(?:CFR|USC)|Ibid|See\b|For (?:more|additional)\b|https?://|.{1,60}(?:Manual|Contract)[,:])",
    re.I,
)


def _lists(sources):
    """Collect consecutive top-level numbered clauses across page boundaries."""
    current = []
    trailing = []
    for page in sources:
        for raw in page["quote"].splitlines():
            line = raw.strip()
            if not line or _HEADER.fullmatch(line):
                continue
            if _FOOTNOTE.match(line) or re.match(r"^https?://", line):
                break
            marker = _MARK.match(line)
            if marker:
                ordinal = int(marker[1] or marker[2])
                if current and ordinal == len(current) + 1:
                    for part, p in trailing:
                        current[-1][0] += " " + part
                        if p not in current[-1][1]:
                            current[-1][1].append(p)
                trailing = []
                if ordinal == 1 or ordinal != len(current) + 1:
                    if current:
                        yield current
                    current = []
                if ordinal == len(current) + 1:
                    current.append([marker[3], [page["page"]]])
                continue
            if not current:
                continue
            last = current[-1]
            # End the item at the next heading or a new paragraph after
            # sentence-ending punctuation. Preserve nested lettered subitems.
            if _SECTION.match(line):
                yield current
                current = []
                trailing = []
                continue
            # Defer a possible second paragraph. A following consecutive
            # number confirms continuation, a new section ends the list.
            if trailing or (re.search(r"[.!?]\d*$", last[0]) and re.match(r"^[A-Z]", line)):
                trailing.append((line, page["page"]))
                continue
            if not re.fullmatch(r"\d{1,3}", line):
                last[0] = (last[0] + " " + line).strip()
                if page["page"] not in last[1]:
                    last[1].append(page["page"])
    if current:
        yield current


def _context(question, sources):
    """Return bounded local excerpts near matching language, never an entire letter."""
    terms = set(lexical_terms(question))
    options = []
    for source in sources:
        text = " ".join(source["quote"].split())
        for i in range(0, len(text), 440):
            part = text[i : i + 720]
            score = sum(1 + int(" " in term) for term in terms.intersection(lexical_terms(part)))
            if score:
                options.append((score, source["page"], i, part))
    result = []
    for score, p, i, part in sorted(options, key=lambda x: -x[0]):
        if not any(q == p and abs(j - i) < 720 for q, j, _ in result):
            result.append((p, i, part))
        if len(result) == 2:
            break
    return [part for _, _, part in sorted(result)]


def resolve(question, checks, sources, number):
    """Return searchable checks, bounded context and review notices."""
    context = _context(question, sources) if sources else []
    listed = _LIST.search(question)
    if not listed:
        return checks, context, []
    value = (listed[1] or listed[2] or "").lower()
    count = int(value) if value.isdigit() else _NUMBERS.index(value) if value else None
    sequences = [
        rows
        for rows in _lists(sources)
        if 2 <= len(rows) <= 24
        and (not count or len(rows) == count)
        and all(1 < len(text) <= 2200 for text, _ in rows)
    ]
    if len(sequences) != 1 or not count:
        return (
            checks,
            context,
            [
                "Check the referenced list in the original. Its entries could not be verified automatically."
            ],
        )
    rows = sequences[0]
    # A list can name the objects without stating the action, polarity or scope.
    # Resolve references additively, regardless of how the parent was phrased.
    additions = [
        dict(id=f"form{number}.list{i}", text=text, sourcePages=pages)
        for i, (text, pages) in enumerate(rows, 1)
    ]
    return checks + additions, context, []

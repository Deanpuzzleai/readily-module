"""Local reading order for an evidence item. No inferred findings or new quotations."""

import re
from collections import Counter
from math import fsum, log, sqrt

from .lexical import lexical_terms, normalize_lexical
from .passages import _HEADER
from .privacy import mask_credentials

# Labels are navigation aids. Excerpts and their source coordinates stay untouched.
_INTRO = re.compile(
    r"^(?:(?:does )?(?:the |your )?p\s*&\s*ps? (?:further )?"
    r"(?:states?|includes?|acknowledges?)\s*(?:that\b)?|(?:[A-Z]|\d+)[.)]\s+)",
    re.I,
)
_STOP = set(
    """a an the and or for with by of on to as at from in where which whom
    whose this these any all each when if upon after before under unless only who has have
    is are do does may shall must can should will be it prior provide provides
    provided ensure include includes including following receive that its such required require
    requires during through their either both other than then per using related
    additional consistent according also further listed beginning begins ending consisting means intended
    allow use whether made responsible start existing called acknowledge specifies describe inform
    explain were was completed""".split()
)
_GENERIC = set(
    """plan plans member members member's provider providers mcp mcps policy policies
    applicable appropriate information necessary requirements provision requirement existing law time
    service services state statements number date following responsible under listed available""".split()
)
_BREAK = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*|[^\w\s]", re.UNICODE)
_LIMIT = re.compile(
    r"\b(?:except\w*|unless|only|prohibit\w*|exclu(?:de\w*|sion\w*)|"
    r"not|cannot|however|limitation\w*|subject to|ineligible|den(?:y|ied|ial)|"
    r"no (?:longer|later than|more than|less than|payment|coverage)|instead of)\b",
    re.I,
)
_DURATION = re.compile(
    r"\b(\d{1,6})\s+(?:(?:business|working|calendar) )?(?:minutes?|hours?|days?|weeks?|months?|years?)\b",
    re.I,
)
_BOILER = re.compile(
    r"^(?:(?:policy|title|department|section|references?|effective date|revised(?: date)?|applicable to)\s*:|page\s+\d+\s+of\s+\d+)",
    re.I,
)


def _phrases(text):
    text = _INTRO.sub("", " ".join(text.split()))
    phrase = []
    for t in _BREAK.findall(text) + ["."]:
        if t[:1].isalnum() and t.lower() not in _STOP:
            phrase.append(t)
        elif phrase:
            yield " ".join(phrase[:7])
            phrase = []


def _summary(raw, width):
    """Shorten the original clause with salient time units, preserving negation."""
    text = _INTRO.sub("", " ".join(_HEADER.sub("", raw).split())).strip()
    if not re.match(r"^(?:no|neither|unless|when|if|only|except)\b", text, re.I):
        text = re.sub(r"^[^,.;]{1,32}\s+(?:must|shall)\s+ensure that ", "", text, flags=re.I)
        if width < 80:
            text = re.sub(r"^[^,.;]{1,32}\s+(?:must|shall)\s+", "", text, flags=re.I)
    text = text.strip(" .:;•»")
    if not text:
        return "Source wording"
    text = text[0].upper() + text[1:]
    if len(text) <= width:
        return text
    periods = list(
        dict.fromkeys(
            m[0].lower().rstrip("s") + ("" if m[1] == "1" else "s")
            for m in _DURATION.finditer(normalize_lexical(text))
        )
    )
    prefix = " / ".join(periods[:2]) + " · " if periods else ""
    if len(prefix) > width * 0.55:
        prefix = periods[0] + " · "
    length = width - len(prefix) - 1
    part = text[: length + 1].rsplit(" ", 1)[0][:length]
    # Avoid fragments such as "within fourteen (14)" without the unit.
    part = (
        re.split(
            r"\s+(?:within\b|no later than\b|occurs? as soon as\b)", part, maxsplit=1, flags=re.I
        )[0]
        if periods
        else part
    )
    part = re.sub(
        r"(?:\s+(?:of|a|to|in|an|the|and|or|with|for|during|as|one|more|following))+$",
        "",
        part,
        flags=re.I,
    )
    return prefix + part.strip(" .:,;") + "…"


def _label(text, score, fallback="Source wording"):
    choices = [p for p in _phrases(text) if len(p) > 2 and any(c.isalpha() for c in p)]
    if not choices:
        return fallback
    topic = max(choices, key=score)
    if len(topic) > 64:
        topic = topic[:63].rsplit(" ", 1)[0] + "…"
    return topic[:1].upper() + topic[1:]


def _quality(phrase):
    unique = set(phrase.lower().split()) - _GENERIC
    return (
        (1 if unique else 0.1) + 0.3 * min(len(unique), 3) - 0.15 * max(len(phrase.split()) - 5, 0)
    )


def _groups(checks):
    frequency = Counter(p for c in checks for p in {x.lower() for x in _phrases(c["text"])})
    compact = len(checks) > 6
    groups = []
    used = set()

    def score(phrase):
        n = frequency[phrase.lower()]
        # Repeated introductions say little about what distinguishes a list entry.
        if not compact and phrase.lower() in used:
            return 0
        if len(checks) > 1 and n > len(checks) * (0.4 if compact else 0.5):
            return _quality(phrase) * 0.15
        return (
            _quality(phrase)
            + (1 + min(n, 10) / 10 if 1 < n and compact else 0)
            - (positions.get(phrase, 0) * 0.17 if compact else 0)
        )

    for i, c in enumerate(checks, 1):
        positions = {p: j for j, p in enumerate(_phrases(c["text"]))}
        label = _label(c["text"], score, f"Check {i}")
        used.add(label.lower())
        if compact and groups and groups[-1]["label"] == label:
            groups[-1]["checks"].append(c["id"])
        else:
            groups.append(dict(label=label, checks=[c["id"]]))
    return groups


def _clean(quote):
    return _BOILER.sub("", " ".join(quote.split()))


def _terms(text):
    return {w for w in lexical_terms(text) if w not in _GENERIC and w not in _STOP}


def _similarity(a, b):
    return len(a & b) / max(1, len(a | b))


_SECTION = re.compile(
    r"(?im)^[ \t]*(?:(?:[ivx]+|\d+)[.)][ \t]+)?"
    r"(?:(?P<refs>references?|reference\(s\)|bibliography|works cited|related documents)"
    r"|purpose|scope|policy|procedures?|definitions?|glossary|revision history|exceptions?"
    r"|attachments?|attachment\(s\)|appendix(?: [a-z])?|board action\(s\)|regulatory agency approval\(s\))"
    r"[ \t:]*$"
)
_ACTION = re.compile(
    r"\b(?:must|shall|will|cannot|may not|required|prohibited|responsible for)\b", re.I
)


def reference_ranges(pages):
    """Index explicit bibliography sections across page breaks, retaining original offsets."""
    result = {}
    current, inside = None, False
    for doc, page, text in pages:
        if current != doc:
            current, inside = doc, False
        start = 0
        for heading in _SECTION.finditer(text):
            if inside:
                result.setdefault((doc, page), []).append((start, heading.start()))
            start, inside = heading.end(), bool(heading["refs"])
        if inside:
            result.setdefault((doc, page), []).append((start, len(text)))
    return result


def curate(item: dict, ranges=None) -> dict:
    """Rank already verified links and preserve the unabridged source pool and check order."""
    candidates = item["evidence"]
    checks = item["checks"]
    title = _summary(item["question"], 90)
    labels = {e["id"]: _summary(e["quote"], 64) for e in candidates}
    if item.get("analysis", {}).get("relations") == "v1":
        # Preserve investigator order within sections. Counting links again
        # would reward a general excerpt for every check it touches.
        return dict(
            item,
            curation=dict(
                title=title,
                groups=_groups(checks),
                labels=labels,
                primary=[e["id"] for e in candidates if e["role"] == "relevant"][:3],
                exceptions=[e["id"] for e in candidates if e["role"] == "qualification"][:2],
            ),
        )
    question = _terms(item["question"])
    check_terms = {c["id"]: _terms(c["text"]) for c in checks}
    target = question.union(*check_terms.values())
    terms = {}
    references = []
    for e in candidates:
        quote = _clean(e["quote"])
        terms[e["id"]] = _terms(quote)
        if (
            ranges
            and e["role"] == "relevant"
            and not _ACTION.search(quote)
            and any(
                a <= e["start"] and e["end"] <= b
                for a, b in ranges.get((e["document"], e["page"]), ())
            )
        ):
            references.append(e["id"])

    count = Counter(t for words in terms.values() for t in words)
    weights = {
        t: (2 if t.isnumeric() else 1.4 if " " in t else 1)
        * log(1 + len(candidates) / (1 + count[t]))
        for t in target
    }

    def match(query, words):
        return fsum(weights[t] for t in query & words) / (1 + fsum(weights[t] for t in query))

    # Semantic links and order from the evidence selector provide a prior. Local text
    # overlap, exact timing and explicit conditions distinguish competing excerpts.
    base = {}
    for position, e in enumerate(candidates):
        key = e["id"]
        words = terms[key]
        quote = _clean(e["quote"])
        linked = e["checks"]
        strength = max((match(check_terms[k], words) for k in linked), default=0)
        score = (
            match(question, words)
            + strength
            + 0.45 * sqrt(len(linked) / max(1, len(checks)))
            + 0.3 / (1 + position / 4)
        )
        if _DURATION.search(normalize_lexical(quote)):
            score += 0.12
        if e["role"] == "qualification" and _LIMIT.search(quote):
            score += 0.35
        if len(quote.split()) < 5:
            score *= 0.5
        if _BOILER.match(e["quote"]) and len(quote.split()) < 16:
            score = 0
        base[key] = score

    def pick(role, maximum):
        visible = []
        pool = [
            e
            for e in candidates
            if e["role"] == role and terms[e["id"]] and e["id"] not in references
        ]
        covered = set()

        def utility(e):
            key = e["id"]
            gain = len(set(e["checks"]) - covered) / max(1, len(e["checks"]))
            overlap = max((_similarity(terms[key], terms[k]) for k in visible), default=0)
            return base[key] * (1 + 0.5 * gain) * (1 - overlap)

        while pool and len(visible) < maximum:
            top = max(pool, key=utility)
            if visible and utility(top) < base[visible[0]] * 0.28:
                break
            if not utility(top):
                break
            visible.append(top["id"])
            covered.update(top["checks"])
            pool.remove(top)
        return visible

    return {
        **item,
        "curation": dict(
            title=title,
            groups=_groups(checks),
            primary=pick("relevant", 3),
            exceptions=pick("qualification", 2),
            labels=labels,
            **({"references": references} if references else {}),
        ),
    }


_HEAD = re.compile(
    r"^(?:(?:[IVX]+|[1-9]\d{0,2})[.)]\s+|(?i:part|chapter|section|appendix)\s+[\w.-]+\b[:. -]*)"
)
_DOTS = re.compile(r"(?<![. …·])(?:[. …·]{3,}|…{2,})(\d{1,5})\s*$")


def sections(pages: list[str]) -> dict[int, str]:
    """Prefer real table-of-contents wording at matching numbered headings."""
    titles = {}
    numbered = {}
    plain = {}
    for n, page in enumerate(pages, 1):
        lines = [s.strip() for s in mask_credentials(page).splitlines() if s.strip()]
        for i, line in enumerate(lines):
            if m := _DOTS.search(line):
                title = line[: m.start()].strip()
                if i and not _HEAD.match(title) and _HEAD.match(lines[i - 1]):
                    title = lines[i - 1] + " " + title
                if title and len(title) < 200:
                    titles[int(m[1])] = title
                continue
            if len(line) > 115 or line.endswith((".", ",", ";")):
                continue
            if (
                _HEAD.match(line)
                and any(c.isalpha() for c in line)
                and not re.search(r"\b(?:must|shall)\b", line, re.I)
            ):
                numbered.setdefault(n, line)
            elif i < 3 and (line.isupper() or line.istitle()) and 1 <= len(line.split()) <= 9:
                plain.setdefault(n, line)
    # Page numbers in a printed table can differ from physical PDF pages.
    # Only admit a contents entry after verifying the corresponding heading.
    matched = {
        n: t
        for n, t in titles.items()
        if 1 <= n <= len(pages)
        and " ".join(t.lower().split()[:4]) in " ".join(pages[n - 1].lower().split())
    }
    headings = matched if len(matched) >= 2 else numbered or plain
    current = "Overview"
    result = {}
    for n in range(1, len(pages) + 1):
        current = headings.get(n, current)
        result[n] = current
    return result

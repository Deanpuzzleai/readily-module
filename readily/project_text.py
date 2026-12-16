"""Local candidate extraction for uploaded PDFs. Keep exact page anchors and surface uncertainty."""

import re

from .form import _CONTROLS, _source_ranges, parse_form
from .privacy import mask_credentials
from .sources import page_spans

_FURNITURE = re.compile(
    r"(?im)^[ \t]*(?:(?:page\s+)?\d{1,5}(?:\s+(?:of|/)\s+\d{1,5})?"
    r"|rev\.[ \t]*[\d/.-]+|APL[ \t-]+\d{2}-\d{3})[ \t]*$"
)
_NUMBER = re.compile(
    r"(?im)^[ \t]*(?:(?:question|q)[ .#]*\d{1,5}[ \t]*[.:)-]?|\d{1,5}[.):-]|\(\d{1,5}\))[ \t\n]+"
)
_QUESTION = re.compile(
    r"(?im)^[ \t]*(?:am|can|could|do|does|did|has|have|is|are|will|would|where|what|when|which|"
    r"how|who|why|describe|explain|identify|list|provide|confirm|specify)\b"
)
_APL = re.compile(
    r"\bAPL[ -]+\d{2}-\d{3},?\s+(?:pages?|pp?\.)\s+(\d{1,5})(?:\s*[-–]\s*(\d{1,5}))?", re.I
)


def _flat(text):
    return " ".join(text.split())


def _furniture(match):
    # A number between lines of prose can be a wrapped deadline, not a page number.
    return not match[0].strip().isdigit() or match.start() == 0 or match.end() == len(match.string)


def _form_row(text, sources, **refs):
    checks = [c for c in re.split(r"(?<=\?)\s+(?=[A-Z])", text) if c]
    return dict(question=text, checks=checks, sources=sources, warnings=[], **refs)


def _questions(pages):
    # Use the template parser when the references are present and unambiguous.
    masked = [
        _FURNITURE.sub(lambda m: " " * len(m[0]) if _furniture(m) else m[0], p) for p in pages
    ]
    text = "\n".join(masked)
    try:
        if _APL.search(text) and all(
            int(m[2] or m[1]) - int(m[1]) <= 500 for m in _APL.finditer(text)
        ):
            return [
                _form_row(
                    r["text"], r["source"], reference=r["reference"], apl_pages=r["apl_pages"]
                )
                for r in parse_form(masked)
            ]
    except ValueError:
        pass

    markers = list(_NUMBER.finditer(text))
    if markers:
        regions = [
            (m.end(), markers[i + 1].start() if i + 1 < len(markers) else len(text))
            for i, m in enumerate(markers)
        ]
    else:
        # Unnumbered questions can wrap lines and pages. Keep text to the next question mark.
        regions = []
        start = 0
        for m in re.finditer(r"\?", text):
            first = _QUESTION.search(text, start, m.end())
            regions.append((first.start() if first else start, m.end()))
            start = m.end()
        prompts = list(_QUESTION.finditer(text, start))
        regions.extend(
            (m.start(), prompts[i + 1].start() if i + 1 < len(prompts) else len(text))
            for i, m in enumerate(prompts)
        )
    items = []
    for start, end in regions:
        control = _CONTROLS.search(text, start, end)
        stop = control.start() if control else end
        wording = _flat(text[start:stop])
        if not wording:
            continue
        item = _form_row(wording, _source_ranges(masked, start, stop))
        if ref := _APL.search(text, start, end):
            first, last = int(ref[1]), int(ref[2] or ref[1])
            if 1 <= first <= last and last - first <= 500:
                item.update(reference=_flat(ref[0]), apl_pages=list(range(first, last + 1)))
            else:
                item["warnings"].append("Check the page range in the original form.")
        items.append(item)
    return items


_BULLET = re.compile(
    r"^(?:[•»▪●◦‣]|(?:[–—-]|\((?:[A-Za-z]|\d{1,4}|[ivxlcdm]{1,4})\)|(?:[A-Za-z]|\d{1,4})[.)])(?=\s))\s*"
)
_MANDATE = re.compile(
    r"\b(?:must|shall|may not|cannot|can not|(?:(?:is|are) (?:required|obligated) to)|"
    r"(?:is|are) (?:responsible for|prohibited from|not (?:permitted|allowed) to)|have to|has to)\b",
    re.I,
)
_UNCERTAIN = re.compile(
    r"\b(?:should|will|expected|require[ds]?|mandatory|prohibited|responsible|within|no later than|"
    r"obligation|need(?:s)? to|deadline|at least)\b",
    re.I,
)
_UNCLEAR = re.compile(
    r"^(?:for (?:example|instance)|e\.g\.|example\b|illustration\b)"
    r"|^no\b.{0,100}\b(?:is|are) required to\b|\bmay not (?:be (?:needed|eligible|available|required)|have)\b",
    re.I,
)
_CHOICE = re.compile(r"\b(?:one of|either|any of|at least \w+ of|options?|alternatives?)\b", re.I)
_SENTENCE = re.compile(r"\b[A-Z]{2,}\.\s+(?=[A-Z])|\n[ \t]*\n")
_EDITION = re.compile(
    r"\((?:updated|revised|effective|amended|new)(?:\s+[^()\n]{0,42}\d{2,4})?\)", re.I
)
_FOOTNOTE = re.compile(
    r"^\d{1,4}\s+(?:for (?:more|additional|further)\b|see\b|refer to\b|source:|https?://|ibid\b)",
    re.I,
)
_REFERENCE = re.compile(
    r"(?:\d+-|\b(?:figure|section|appendix|table|exhibit|attachment|chapter|page|part)"
    r"|\([a-z0-9]+\)\s+(?:and|or))$",
    re.I,
)
_LIST_LABEL = re.compile(r"(?:\d+|[A-Za-z])\.\s+")
_OPEN_PAGE = re.compile(r"\b(?:the|an?|each|their|its)(?: [a-z]+)?$")
_ADVISORY = re.compile(
    r"\b(?:should|encourag(?:e[ds]?|ing)|recommend(?:s|ed)?|may (?:choose|opt)|best practice"
    r"|(?:do|does) not have to)\b",
    re.I,
)
_PERIOD = re.compile(
    r"\b(?:period|duration|term|window|interval|time ?(?:limit|frame))\s+"
    r"(?:is|will be|shall be|must be|lasts?(?: for)?)\s+(?:\d+|[a-z]+(?:-\w+)?)\s+"
    r"(?:(?:calendar|business|working) )?(?:hours?|days?|weeks?|months?|years?)\b",
    re.I,
)
_CLOCK = re.compile(
    r"\bwithin (?:\d+|[a-z-]+) (?:(?:business|calendar|working) )?"
    r"(?:hours?|days?|weeks?|months?) for ",
    re.I,
)
# Only infer a shared subject for recognisable coordinated actions. Leave noun lists and OR intact.
_COORDINATE = re.compile(
    r"(?:[,;]\s*(?:and\s+)?|\s+and\s+)(?=(?:notify|inform|document|maintain|verify|record|provide|"
    r"issue|send|track|report|review|retain|respond|ensure|assess|obtain|submit|update|monitor|"
    r"process|conduct|offer|complete|develop|implement|include|allow|make|file|deliver|store|"
    r"approve|assign|keep|pay|cover|contact|create|train|disclose|remove|protect|preserve)\s+)",
    re.I,
)


def _guidance_only(text, prior=""):
    """Leave advisory language visible in coverage without turning it into a duty."""
    text = _BULLET.sub("", text)
    if _UNCLEAR.search(text) or _FOOTNOTE.match(text):
        return True
    # Distinguish inability in a case vignette from an explicit prohibition.
    if re.search(r"\bcan ?not\b", text, re.I) and not _MANDATE.search(
        re.sub(r"\bcan ?not\b", "", text, flags=re.I)
    ):
        if re.search(
            r"\b(?:if|when|who|which)\s+(?:\w+\s+){0,3}can ?not\b", text, re.I
        ) or re.search(
            r"\b(?:examples?|illustrations?|case stud(?:y|ies))\b[^:]{0,160}:[^:]*$", prior, re.I
        ):
            return True
    if _ADVISORY.search(text):
        # A separate explicit obligation in the same paragraph still needs review.
        return not _MANDATE.search(re.sub(r"\b(?:do|does) not have to\b", "", text, flags=re.I))
    return False


def _periods(text):
    """A policy can state several fixed terms declaratively, without 'must'."""
    first = _PERIOD.search(text)
    if not first:
        return []
    start = max(text.rfind(c, 0, first.start()) for c in ",:") + 1
    clauses = re.split(r"(?:;\s*(?:and\s+)?|,?\s+and\s+)", text[start:].strip(), flags=re.I)
    if len(clauses) < 2 or not all(_PERIOD.search(c) for c in clauses):
        return [text]
    if re.search(r"\b(?:or|if|except|unless|when)\b", text[first.start() :], re.I):
        return [text]
    return [f"{text[:start]} {c}".strip() for c in clauses]


def _checks(text):
    """Search paired deadlines independently while keeping the full duty visible."""
    clocks = list(_CLOCK.finditer(text))
    if len(clocks) == 2:
        a, b = (m.start() for m in clocks)
        # A trailing qualification may apply to both deadlines. Keep the
        # original wording when its scope cannot be inferred from the text.
        if re.search(r"\b(?:if|when|unless|except|provided that|subject to)\b", text[a:], re.I):
            return [text]
        clause = text[a:b]
        if clause.lower().endswith(" and ") and not re.search(r"[,;().]|\bor\b", clause, re.I):
            end = re.search(r"[,;().]", text[b:])
            tail = text[b + end.start() :] if end else ""
            return [text[:a] + clause[:-5] + tail, text[:a] + text[b:]]
    return [text]


def _actions(sentence, prior=""):
    """Keep each original sentence in the source even when checks share an actor or qualifier."""
    if _guidance_only(sentence, prior):
        return []
    if periods := _periods(sentence):
        return periods
    modal = _MANDATE.search(sentence)
    if not modal:
        return [sentence] if re.search(r"\bappl(?:y|ies) only to\b", sentence, re.I) else []
    if modal[0].lower() in {"cannot", "can not"}:
        return [sentence]
    prefix = sentence[: modal.start()]
    body = sentence[modal.end() :].strip()
    if not body:
        return []
    if re.search(r"\b(?:or|unless|except|provided that|if|when)\b", body, re.I):
        return [sentence]
    # Repeated modals can introduce an independent actor or repeat the first actor.
    if _MANDATE.search(body):
        clauses = []
        for repeated in _MANDATE.finditer(sentence, modal.end()):
            before = sentence[modal.end() : repeated.start()]
            separators = list(re.finditer(r"\s+and\s+|[;,]\s*(?:and\s+)?", before, re.I))
            if not separators:
                return [sentence]
            cut = separators[-1]
            clauses.append(prefix + modal[0] + before[: cut.start()])
            prefix = before[cut.end() :] or prefix
            modal = repeated
        clauses.append(prefix + sentence[modal.start() :])
        return clauses
    if modal[0].lower() not in ("must", "shall") or body.lower().startswith(("not ", "either ")):
        return [sentence]
    parts = _COORDINATE.split(body)
    if len(parts) > 1 and all(len(part.split()) >= 2 for part in parts):
        return [sentence[: modal.end()] + " " + part for part in parts]
    return [sentence]


def _blocks(pages):
    """Preserve a ledger entry for every nonblank block, including headers and context."""
    for page, raw in enumerate(pages, 1):
        cuts = {s["start"] for s in page_spans("source", page, raw)}
        cuts.update(m.end() for m in _SENTENCE.finditer(raw))
        cuts.update(m.start() for m in _EDITION.finditer(raw))
        cuts.add(len(raw))
        for m in _FURNITURE.finditer(raw):
            if _furniture(m):
                cuts.update(m.span())
        previous = ""
        for line in re.finditer(r"(?m)^[ \t]*(\S[^\n]*)", raw):
            value = line[1].strip()
            # Generic sentence segmentation confuses "1. The ..." with two
            # sentences and wrapped references such as "Table\n3." with lists.
            continued = _REFERENCE.search(previous) and re.match(r"(?:\d+[.)]|\(\w+\))", value)
            previous = value
            if continued:
                cuts.discard(line.start(1))
                continue
            if _FOOTNOTE.match(value):
                cuts.add(line.start())
            elif _BULLET.match(value) or re.fullmatch(r"(?:\d+|[A-Za-z])\.", value):
                cuts.add(line.start())
                if marker := _LIST_LABEL.match(raw, line.start(1)):
                    cuts.discard(marker.end())
            elif (
                (value.istitle() or value.isupper())
                and not value.endswith((".", ":", ";", ","))
                and not _MANDATE.search(value)
            ):
                cuts.update(line.span())
        points = sorted(cuts)
        for a, b in zip(points, points[1:]):
            segment = raw[a:b]
            if not segment.strip():
                continue
            start = a + len(segment) - len(segment.lstrip())
            end = a + len(segment.rstrip())
            yield dict(page=page, start=start, end=end), raw[start:end]


def _narrative(pages):
    ledger, locations, groups = [], [], []
    for loc, text in _blocks(pages):
        i = len(ledger)
        ledger.append(dict(page=loc["page"], text=text, numbers=[], disposition="context"))
        locations.append(loc)
        if _FURNITURE.fullmatch(text) or _FOOTNOTE.match(text):
            continue
        if groups:
            previous = groups[-1][-1]
            if (
                locations[previous]["page"] + 1 == loc["page"]
                and not _BULLET.match(text)
                and (
                    text[0].islower()
                    or text[0].isdigit()
                    or _MANDATE.match(text)
                    or _OPEN_PAGE.search(ledger[previous]["text"])
                    or _MANDATE.search(ledger[previous]["text"])
                )
                and not ledger[previous]["text"].endswith((".", "!", "?", ":", ";"))
            ):
                groups[-1].append(i)
                continue
        groups.append([i])

    def wording(ids):
        return _flat(" ".join(ledger[i]["text"] for i in ids))

    items = []

    def include(text, ids, notice=None):
        items.append(
            dict(
                question=text,
                checks=_checks(text),
                sources=[locations[i] for i in ids],
                warnings=[notice] if notice else [],
            )
        )
        for i in ids:
            ledger[i]["numbers"].append(len(items))
            ledger[i]["disposition"] = "mapped"

    k = 0
    while k < len(groups):
        ids = groups[k]
        k += 1
        sentence = wording(ids)
        clean = _BULLET.sub("", sentence)
        modal = _MANDATE.search(clean)
        first = locations[ids[0]]
        prior = pages[first["page"] - 1][: first["start"]]
        if (
            modal
            and (clean.endswith(":") or modal.end() == len(clean))
            and not _guidance_only(clean, prior)
        ):
            bullets = []
            while k < len(groups) and _BULLET.match(wording(groups[k])):
                bullets.append(groups[k])
                k += 1
            if bullets:
                if _CHOICE.search(clean) or any(
                    re.search(r"\bor[.;]?$", wording(b), re.I) for b in bullets
                ):
                    all_ids = ids + [i for b in bullets for i in b]
                    include(wording(all_ids), all_ids, "Review the allowed choices together.")
                else:
                    for b in bullets:
                        include(
                            clean + " " + wording(b),
                            ids + b,
                            "Check the shared list introduction and scope.",
                        )
                continue
        actions = _actions(clean, prior) if not clean.endswith(":") else []
        for action in actions:
            include(
                action,
                ids,
                "Check the shared wording and conditions." if len(actions) > 1 else None,
            )
        if not actions and (
            _MANDATE.search(clean) or _UNCERTAIN.search(clean) or _BULLET.match(sentence)
        ):
            for i in ids:
                ledger[i]["disposition"] = "unresolved"
    return items, ledger


def extract(role: str, pages: list[str]) -> tuple[list[dict], list[dict]]:
    """Return source-backed review candidates, never compliance findings or invented requirements."""
    pages = [mask_credentials(p) for p in pages]
    if role == "form":
        return _questions(pages), []
    if role in {"guide", "apl"}:
        return _narrative(pages)
    raise ValueError("Expected form, guide or apl")

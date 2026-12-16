"""Derive the search program from regulatory headers, never from member examples."""

import re
from datetime import datetime

PROGRAMS = ("Medi-Cal", "OneCare Connect", "OneCare", "PACE", "Administrative")
_PROGRAM = re.compile(r"\b(?:" + "|".join(PROGRAMS) + r")\b", re.I)
_LABELS = {p.casefold(): p for p in PROGRAMS}
_APL = re.compile(r"\b(?:ALL PLAN LETTER(?:\s+\(APL\))?|APL)\s+(\d{2}-\d{3})\b", re.I)
_SUBMISSION = (
    r"^[ \t]*SUBMISSION ITEM:[^\n]*(?:\n(?!\s*(?:☐|☒|☑|REVIEWER:|DATE:|"
    r"SUBMISSION ITEM:|\d+[.)]|$))[^\n]+){0,3}"
)
_FIELD = re.compile(
    r"^[ \t]*(?:program|audience|applicable to|applies to|line of business|to)"
    r"[ \t]*:([^\n]*)",
    re.I | re.M,
)


def _label(value):
    if isinstance(value, str):
        return _LABELS.get(" ".join(value.split()).casefold())
    return None


def _one(pattern, text, field):
    matches = list(re.finditer(pattern, text, re.I | re.M))
    if len(matches) != 1:
        raise ValueError(f"Review scope requires one unambiguous {field}")
    return matches[0]


def _program(text):
    labels = {m[0].casefold() for m in _PROGRAM.finditer(text)}
    if len(labels) != 1 or re.search(r"\b(?:non|except|excluding|not)\b", text, re.I):
        raise ValueError("Review scope has an unknown or ambiguous program")
    return next(label for label in PROGRAMS if label.casefold() in labels)


def _audience(text):
    program = _program(text)
    if not re.fullmatch(
        rf"(?:all )?{re.escape(program)} (?:managed care )?(?:health )?plans",
        " ".join(text.split()),
        re.I,
    ):
        raise ValueError("Review scope needs an explicit plan audience")
    return program


def _apl_program(pages):
    """Use the addressee only when the first page is an identifiable letter."""
    _one(r"^ALL PLAN LETTER[ \t]+(\d{2}-\d{3})[ \t]*$", pages[0], "APL identifier")
    address = _one(r"^TO:[ \t]*([^\n]+)", pages[0], "APL addressee")
    issued = _one(r"^DATE:[ \t]*([^\n]+)", pages[0], "APL date")
    _one(r"^SUBJECT:[ \t]*([^\n]+)", pages[0], "APL subject")
    datetime.strptime(issued[1].strip(), "%B %d, %Y")
    return _audience(address[1])


def _guide_program(pages):
    """A guide's introduction can explicitly identify its target plans."""
    audience = [
        m
        for page in pages[:10]
        for m in re.finditer(
            r"\bintended to serve as a resource for\s+([^.]{1,90}?\b(?:health )?plans)\b",
            page,
            re.I,
        )
    ]
    if len(audience) != 1:
        raise ValueError("Verify guide audience")
    updated = _one(r"^Updated[ \t]+([A-Za-z]+ \d{4})[ \t]*$", pages[0], "guide edition")
    datetime.strptime(updated[1], "%B %Y")
    return _audience(audience[0][1])


def _declaration(value):
    match = re.fullmatch(
        rf"(?:all )?({_PROGRAM.pattern})(?: managed care)?(?: (?:health )?plans?)?",
        " ".join(value.split()),
        re.I,
    )
    return _label(match[1]) if match else None


def _submission_program(item):
    value = " ".join(item.split(":", 1)[1].split())
    if label := _declaration(value):
        return label
    # A wrapped APL title may name the audience after the subject.
    if len(_APL.findall(value)) == 1:
        label = _program(value)
        if re.search(rf"\b{re.escape(label)} managed care\b", value, re.I):
            return label
    return None


def upload_program(role, pages):
    """Use a source audience or an explicit cover label, never a keyword in prose."""
    if not pages:
        return None
    labels = set()
    if role in {"apl", "guide"}:
        try:
            labels.add(_apl_program(pages) if role == "apl" else _guide_program(pages))
        except ValueError:
            pass

    # A bare program is a heading only at the start. Later lines can be wrapped
    # examples or exclusions. Named fields must contain the complete audience.
    header = pages[0].strip()
    if len(header) > 1600:
        header = header[:1600].rpartition("\n")[0]
    labels.update(_declaration(value) for value in _FIELD.findall(header))
    for line in header.splitlines():
        heading = _declaration(line)
        if not heading:
            break
        labels.add(heading)
    if role == "form" and re.search(_SUBMISSION, header, re.I | re.M):
        try:
            item = _one(_SUBMISSION, header, "submission item")[0]
            labels.add(_submission_program(item))
        except ValueError:
            return None
    return labels.pop() if len(labels) == 1 else None


def _markings(doc):
    values = doc.get("programs")
    if not values or not isinstance(values, (list, tuple)):
        return set()
    labels = {_label(value) for value in values}
    return set() if None in labels else labels


def eligible(doc, program):
    """Exclude only when every marked program is known and outside the audience."""
    audience = _label(program)
    labels = _markings(doc)
    return not audience or not labels or audience in labels

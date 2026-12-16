"""Read policy cover fields and check revision dates against page headers."""

import re
from datetime import datetime

_CODE = r"[A-Z]{2,3}\.\d{4}[a-z]?"
_REVISION = re.compile(
    r"\b(?:last revised|revised(?: date)?|revision date)\s*:[ \t]*(?:\n(?=\d))?([^\n]*)",
    re.IGNORECASE,
)
_PROGRAMS = re.compile(r"(?im)^[ \t]*Applicable to:[ \t\n]*((?:[☐☒☑][^\n]*\n?[ \t]*)*)")


def _revision(pages: list[str], warnings: list[str]) -> str | None:
    # Never infer a revision from approval, effective date, history rows or file name.
    dates = {}
    for number, text in enumerate(pages, 1):
        if number > 1:
            # Running headers include a page label, policy title and revision.
            text = text[:450]
            if not re.match(r"\s*Page \d+ of \d+", text, re.I):
                continue
        for value in _REVISION.findall(text):
            value = value.strip()
            try:
                fmt = "%Y-%m-%d" if "-" in value else "%m/%d/%Y"
                value = datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                if value.lower() in {"not applicable", "n/a", ""}:
                    value = "unavailable"
                else:
                    value = "unreadable"
            dates.setdefault(value, number)

    if len(dates) == 1 and not {"unavailable", "unreadable"}.intersection(dates):
        return next(iter(dates))
    detail = ", ".join(f"{value} (p. {page})" for value, page in dates.items())
    warnings.append("Revision date unclear: " + (detail or "no revision label found"))
    return None


def parse_policy(filename: str, pages: list[str]) -> dict:
    """Return printed metadata. Unknown or conflicting fields require review."""
    cover = pages[0] if pages else ""
    warnings = []
    # Some PDF tables put all four labels before their corresponding values.
    columns = re.search(
        rf"(?im)^Policy:\s*Title:\s*Department:\s*Section:\s*({_CODE})[ \t]*\n([^\n]+)",
        cover,
    )
    if columns:
        code, title = columns.groups()
    else:
        codes = set(re.findall(rf"(?im)^[ \t]*Policy:[ \t]*({_CODE})[ \t]*$", cover))
        code = codes.pop() if len(codes) == 1 else ""
        titles = re.findall(
            r"(?ims)^[ \t]*Title:[ \t]*(.*?)"
            r"(?=^[ \t]*(?:Department|Section|CEO Approval|Effective Date|Revised Date|Applicable to):|\Z)",
            cover,
        )
        title = titles[0] if len(titles) == 1 else ""
    title = " ".join(title.split()) or None
    if not code:
        warnings.append("Policy code missing or ambiguous on cover")
    elif (prefix := re.match(_CODE, filename, re.I)) and prefix[0].lower() != code.lower():
        warnings.append("Policy code differs from filename")
    if not title:
        warnings.append("Title missing or ambiguous on cover")

    programs = []
    fields = _PROGRAMS.findall(cover)
    if len(fields) == 1:
        for label in re.findall(r"[☒☑]\s*([^☒☑☐\n]+)", fields[0]):
            programs.append(label.strip())
    if not programs:
        warnings.append("No confirmed program markings on cover")
    return {
        "code": code,
        "title": title,
        "revised": _revision(pages, warnings),
        "programs": programs,
        "warnings": warnings,
    }

"""Group page spans into contiguous passages for policy search."""

import re
from collections.abc import Iterator

# A page header and its first sentence sometimes share a span. Only omit spans
# wholly inside a recognizable header, preserving every mixed span as-is.
_HEADER = re.compile(
    r"(Page \d+ of \d+ .{0,300}?)\s+Revised(?: Date)?:\s*"
    r"(?:\d{1,2}/\d{1,2}/\d{4}|Not Applicable|N/A)[ \t]*(?:\n|$)",
    re.I | re.S,
)
_HEADING = re.compile(r"(?:[A-Z]|[IVX]+)\.\s")
_LABEL = re.compile(r"(?:[A-Za-z]|[IVX]+|\d+)[.)]")


def _groups(text: str, spans: list[dict], doc: dict, page: int) -> Iterator[list[dict]]:
    """Use ~900–1,400 characters as a size target. Keep long spans intact."""
    if page > 1 and doc.get("title") and doc.get("code") and (header := _HEADER.match(text)):
        label = f"Page {page} of {doc['pages']} {doc['code']}: {doc['title']}"
        if header[1].split() == label.split():
            spans = [s for s in spans if s["end"] > header.end()] or spans
    first = 0
    for i, current in enumerate(spans[:-1]):
        start = spans[first]["start"]
        if spans[-1]["end"] - start <= 1400:
            break
        body = text[current["start"] : current["end"]]
        # Keep number labels, headings and list introductions with their content.
        if _LABEL.fullmatch(body) or body.endswith(":") or (len(body) < 80 and body.isupper()):
            continue
        size = current["end"] - start
        following = spans[i + 1]
        if (
            following["end"] - start > 1400
            or (size >= 700 and _HEADING.match(text, following["start"]))
            or (size >= 900 and body.endswith((".", "?", "!")))
        ):
            yield spans[first : i + 1]
            first = i + 1
    yield spans[first:]

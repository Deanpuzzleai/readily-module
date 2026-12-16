"""Native PDF text and reproducible, page-local source coordinates."""

import json
import re
from collections.abc import Iterator
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pypdfium2 as pdf

PARSER = f"pdfium-{version('pypdfium2')}-lf-v1"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def encode(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _extract(raw: bytes) -> list[str]:
    doc = pdf.PdfDocument(raw)
    pages = []
    try:
        for page in doc:
            try:
                text = page.get_textpage()
                try:
                    pages.append(text.get_text_bounded().replace("\r\n", "\n"))
                finally:
                    text.close()
            finally:
                page.close()
    finally:
        doc.close()
    return pages


# Sentence boundaries and outline labels. A locator is not a semantic judgment.
_BREAK = re.compile(
    r"\n(?=(?:[A-Z]+\.|\d+[.)]|[a-z]\.|[»•▪])\s|"
    r"(?:Policy|Title|Revised(?: Date)?|Effective Date|Department|Applicable to|Section):)"
    r"|(?<=[?!])\s+|(?<=[a-z0-9)]\.)\s+(?=[A-Z])"
)


def page_spans(doc_id: str, page: int, text: str) -> Iterator[dict]:
    """Cover all non-whitespace text. Offsets are Unicode code points, end exclusive."""
    starts = [0, *(m.end() for m in _BREAK.finditer(text)), len(text)]
    for start, end in zip(starts, starts[1:]):
        part = text[start:end]
        if not part.strip():
            continue
        left = start + len(part) - len(part.lstrip())
        right = start + len(part.rstrip())
        yield {
            "id": f"{doc_id}.{page}.{left}.{right}",
            "document": doc_id,
            "page": page,
            "start": left,
            "end": right,
        }


def source_text(pages: list[str], locator: dict) -> str:
    """Resolve an inventory locator without accepting negative or clipped slices."""
    number, start, end = (locator[key] for key in ("page", "start", "end"))
    if not (1 <= number <= len(pages) and 0 <= start < end <= len(pages[number - 1])):
        raise ValueError(f"Invalid source range on page {number}")
    return pages[number - 1][start:end]


def check_spans(text: str, spans: list[dict]) -> None:
    cursor = 0
    for span in spans:
        start, end = span["start"], span["end"]
        if not cursor <= start < end <= len(text) or text[cursor:start].strip():
            raise ValueError(f"Broken coverage at {span['id']}")
        cursor = end
    if text[cursor:].strip():
        raise ValueError("Unmapped end of page")

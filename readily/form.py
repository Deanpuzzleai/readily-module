"""Extract numbered review items and page-local source ranges from a DHCS form."""

import re

_REVISION = re.compile(r"(?im)^[ \t]*Rev\.[ \t]*\d{1,2}/\d{4}[ \t]*$")
_NUMBER = re.compile(r"(?m)^[ \t]*(\d+)\.[ \t\n]+")
_CONTROLS = re.compile(
    r"(?im)(?:^|(?<=\?))[ \t]*(?:yes[ /☐✓\t]+no\b|"
    r"(?:citations?|response|answer|reviewer(?:'s)?[ \t]+(?:notes?|comments?)|\(?reference)[ \t]*:)"
)
# Bound page digits before expanding a range from an untrusted PDF.
_REFERENCE = re.compile(
    r"\(\s*Reference:\s*(APL\s+\d{2}-\d{3},\s*pages?\s+(\d{1,5})"
    r"(?:\s*[-–]\s*(\d{1,5}))?)\s*\)",
    re.IGNORECASE,
)


def _source_ranges(pages: list[str], start: int, end: int) -> list[dict]:
    """Map a range in the newline-joined text back to nonempty page slices."""
    ranges = []
    offset = 0
    for number, page in enumerate(pages, 1):
        if offset >= end:
            break
        left = max(start - offset, 0)
        fragment = page[left : end - offset]
        if fragment.strip():
            ranges.append(
                {
                    "page": number,
                    "start": left + len(fragment) - len(fragment.lstrip()),
                    "end": left + len(fragment.rstrip()),
                }
            )
        offset += len(page) + 1
    return ranges


def parse_form(pages: list[str]) -> list[dict]:
    """Parse the numbered, APL-referenced template. Offsets are half-open code points."""
    # Mask repeated page labels in place so source offsets refer to the original text.
    masked = [_REVISION.sub(lambda m: " " * len(m[0]), page) for page in pages]
    text = "\n".join(masked)
    starts = list(_NUMBER.finditer(text))
    if not starts:
        raise ValueError("No numbered questions found")

    items = []
    for index, marker in enumerate(starts):
        number = int(marker[1])
        if number != index + 1:
            raise ValueError(f"Expected question {index + 1}, found {number}")
        stop = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        # The reference ends the question even when answer controls are on another page.
        refs = list(_REFERENCE.finditer(text, marker.end(), stop))
        if len(refs) != 1:
            raise ValueError(f"Question {number} needs exactly one APL page reference")
        ref = refs[0]
        first, last = int(ref[2]), int(ref[3] or ref[2])
        if not 1 <= first <= last:
            raise ValueError(f"Invalid APL page range for question {number}")
        control = _CONTROLS.search(text, marker.end(), ref.start())
        end = control.start() if control else ref.start()
        source = _source_ranges(masked, marker.end(), end)
        if not source:
            raise ValueError(f"Question {number} has no wording")
        items.append(
            {
                "number": number,
                "text": " ".join(text[marker.end() : end].split()),
                "reference": " ".join(ref[1].split()),
                "apl_pages": list(range(first, last + 1)),
                "source": source,
            }
        )
    return items

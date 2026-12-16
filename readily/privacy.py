"""Keep URL credentials out of provider requests and page previews.

Detection covers known credential parameters. Original source files and citation
coordinates remain unchanged.
"""

import re
from collections.abc import Iterator

# PDF wrapping can split the field name or value. Encoded redirect URLs may carry
# an additional layer of percent escaping. Fold only a search copy of the names.
_ESCAPE = re.compile(r"%(?:25){0,2}([a-f0-9]{2})|\\+[nrt]|\s+", re.I)
_FIELD = re.compile(
    r"(?:(?:access|refresh|auth|id|oauth|security)[_-]?token|api[_-]?key|signature|"
    r"client[_-]?secret|x-(?:amz|goog)-credential|[?&;](?:key|token|password|auth|sig))=",
    re.I,
)
_GAP = re.compile(r"(?:\s|\\+[nrt])*")
_WRAP = re.compile(r"[ \t]*(?:(?:\r|\n|\\+[nr])[ \t]*)+")
_VALUE = re.compile(r'[^&\s\\"<>]+')


def _value_ranges(text: str, *, include_masked=False) -> Iterator[tuple[int, int]]:
    if "=" not in text and "%" not in text:
        return
    # Map every character in the folded copy to its exclusive original end.
    parts, ends = [], []
    prev = 0
    for match in _ESCAPE.finditer(text):
        parts.append(text[prev : match.start()])
        ends.extend(range(prev + 1, match.start() + 1))
        if match[1]:
            parts.append(chr(int(match[1], 16)))
            ends.append(match.end())
        prev = match.end()
    parts.append(text[prev:])
    ends.extend(range(prev + 1, len(text) + 1))
    consumed = 0
    for field in _FIELD.finditer("".join(parts)):
        position = ends[field.end() - 1]
        if position < consumed:
            continue
        start = _GAP.match(text, position).end()
        while value := _VALUE.match(text, start):
            consumed = value.end()
            if include_masked or value[0].strip("*"):
                yield value.span()
            continuation = _WRAP.match(text, consumed)
            if not continuation:
                break
            start = continuation.end()


def has_credentials(text: str) -> bool:
    """Detect an unmasked value without recording any portion of the value."""
    return next(_value_ranges(text), None) is not None


def restricted_originals(pages: dict[tuple[str, int], str]) -> set[str]:
    """A single affected page rules out serving the entire original file."""
    return {
        doc
        for (doc, _), text in pages.items()
        if next(_value_ranges(text, include_masked=True), None) is not None
    }


def mask_credentials(text: str) -> str:
    """Preserve source offsets, JSON boundaries and line breaks on a display copy."""
    parts = []
    prev = 0
    for start, end in _value_ranges(text):
        parts.extend((text[prev:start], "*" * (end - start)))
        prev = end
    return "".join(parts) + text[prev:] if parts else text


def require_safe_text(*values: str) -> None:
    if any(has_credentials(value) for value in values):
        raise ValueError(
            "Possible URL credentials in provider input. Review the source before retrying."
        )

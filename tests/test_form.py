import pytest

from readily.form import parse_form


def _reconstruct(pages, item):
    parts = []
    for span in item["source"]:
        page = pages[span["page"] - 1]
        assert 0 <= span["start"] < span["end"] <= len(page)
        part = page[span["start"] : span["end"]]
        assert part == part.strip()
        parts.append(part)
    return " ".join(" ".join(parts).split())


def test_question_wraps_pages_but_reference_and_controls_are_excluded():
    pages = [
        "Review 📝\n  1.   Who sends the letter?  \nWhen does  ",
        "Rev. 03/2025\n  it arrive? \n(Reference: APL 99-001,\npages 2–4)",
        "Rev. 03/2025\nYes No\nCitation\n2. Who signs it?\n",
        "Rev. 03/2025\n(Reference: APL 99-001, page 5)\nYes No\nCitation:",
    ]
    first, second = parse_form(pages)
    assert first["text"] == "Who sends the letter? When does it arrive?"
    assert first["reference"] == "APL 99-001, pages 2–4"
    assert first["apl_pages"] == [2, 3, 4]
    assert [s["page"] for s in first["source"]] == [1, 2]
    assert second["text"] == "Who signs it?"
    assert second["apl_pages"] == [5]
    assert [s["page"] for s in second["source"]] == [3]
    for item in (first, second):
        assert _reconstruct(pages, item) == item["text"]


@pytest.mark.parametrize(
    "body",
    [
        "No items",
        "1. Missing reference?",
        "1. (Reference: APL 99-001, page 3)",
        "1. Ambiguous? (Reference: APL 99-001, page 3) (Reference: APL 99-001, page 4)",
        "1. Reversed? (Reference: APL 99-001, pages 8-7)",
        "1. Impossible? (Reference: APL 99-001, page 0)",
        "1. Unbounded? (Reference: APL 99-001, pages 1-900000000)",
        "1. First? (Reference: APL 99-001, page 1)\n1. Duplicate? (Reference: APL 99-001, page 2)",
        "1. First? (Reference: APL 99-001, page 1)\n3. Third? (Reference: APL 99-001, page 3)",
    ],
)
def test_invalid_inventory_is_flagged(body):
    with pytest.raises(ValueError):
        parse_form([body])

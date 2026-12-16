import pytest

from readily.policies import parse_policy


def test_printed_metadata_after_body_with_wrapped_title_and_checkboxes():
    pages = [
        "I. PURPOSE\nReferences XX.4321 and ☒ Unrelated.\n"
        "Policy: ZZ.1234a\nTitle: A title\non two lines\nDepartment: Testing\n"
        "CEO Approval: 12/31/2026\nEffective Date: 02/01/1999\n"
        "Revised Date: 03/01/2024\nApplicable to: ☒ OneCare Connect\n"
        "☐ OneCare\n☑ PACE\n☐ Administrative",
        "Page 2 of 2 ZZ.1234a: A title Revised: \n03/01/2024",
    ]
    assert parse_policy("ZZ.1234a_CEO20261231.pdf", pages) == {
        "code": "ZZ.1234a",
        "title": "A title on two lines",
        "revised": "2024-03-01",
        "programs": ["OneCare Connect", "PACE"],
        "warnings": [],
    }


def test_column_order_and_filename_disagreement():
    text = (
        "Policy:\nTitle:\nDepartment:\nSection:\nZZ.1234\nExample title\n"
        "Department name\nSection name\nLast Revised: 2024-11-01\n"
        "Applicable to: ☐ Medi-Cal ☒ OneCare"
    )
    record = parse_policy("ZZ.8888_CEO20261231.pdf", [text])
    assert record["code"] == "ZZ.1234"
    assert record["title"] == "Example title"
    assert record["revised"] == "2024-11-01"
    assert record["programs"] == ["OneCare"]
    assert any("filename" in warning for warning in record["warnings"])


@pytest.mark.parametrize("line", ["", "Revised Date: Not Applicable", "Revision Date: 02/30/2024"])
def test_no_guesses_from_filename_effective_date_or_approval(line):
    text = "Effective Date: 01/01/2024\nCEO Approval: 02/02/2024\n" + line
    record = parse_policy("ZZ.1234_CEO20240202_v20240101.pdf", [text])
    assert record["revised"] is None
    assert not record["code"] and not record["title"] and not record["programs"]
    assert record["warnings"]


def test_conflicting_running_header_preserves_both_page_numbers():
    record = parse_policy(
        "ZZ.1001.pdf",
        [
            "Policy: ZZ.1001\nRevised Date: 03/01/2024",
            "Page 2 of 3 ZZ.1001: Test Revised: 03/01/2024",
            "Page 3 of 3 ZZ.1001: Test Revised: 03/01/2023",
        ],
    )
    assert record["revised"] is None
    assert any("p. 1" in issue and "p. 3" in issue for issue in record["warnings"])

"""Synthetic uploads. No saved assessment, network access or prepared project required."""

import pytest

from readily.project_text import extract
from readily.sources import source_text


def quotes(pages, item):
    return [source_text(pages, span) for span in item["sources"]]


@pytest.mark.parametrize("reference", ["", "\n(Reference: APL 98-011, page 3)"])
@pytest.mark.parametrize("field", [" Answer:", "\nReviewer notes:", " Response :", "\nCitations:"])
def test_labeled_answers_cannot_seed_questions_or_their_searches(reference, field):
    question = "Who signs the ledger? Is a witness required?"
    pages = ["1. " + question + field + " See sample answer in the file." + reference]
    (item,), _ = extract("form", pages)
    assert item["question"] == question
    assert " ".join(item["checks"]) == question
    assert quotes(pages, item) == [question]
    if reference:
        assert item["apl_pages"] == [3]


def test_form_uses_anchored_references_without_copying_answer_controls():
    pages = [
        "1. Does the policy assign responsibility? Who must sign?\n(Reference: APL 91-006, page 5)\nYes No",
        "2. Are notices sent within\n3 days?\n(Reference: APL 91-006, pages 8–9)\nCitation:",
    ]
    (a, b), ledger = extract("form", pages)
    assert ledger == []
    assert a["checks"] == ["Does the policy assign responsibility?", "Who must sign?"]
    assert b["apl_pages"] == [8, 9]
    assert b["reference"] == "APL 91-006, pages 8–9"
    assert quotes(pages, b) == ["Are notices sent within\n3 days?"]


def test_numbered_form_without_an_apl_keeps_continuations_and_unicode_coordinates():
    pages = [
        "🗎 Filing\nQ7: Describe the appeals process.\nResponse:\nQ8: Do contractors",
        "Page 2\n notify the member?\nYes No",
    ]
    (a, b), _ = extract("form", pages)
    assert quotes(pages, a) == ["Describe the appeals process."]
    assert quotes(pages, b) == ["Do contractors", "notify the member?"]
    assert b["question"] == "Do contractors notify the member?"
    assert "apl_pages" not in b


def test_unnumbered_questions_and_missing_questions():
    (a, b, c), _ = extract(
        "form",
        ["Annual audit\nWho handles\nurgent requests? When? \nDoes the policy specify hours?"],
    )
    assert [row["question"] for row in (a, b, c)] == [
        "Who handles urgent requests?",
        "When?",
        "Does the policy specify hours?",
    ]
    assert extract("form", ["An introductory paragraph."]) == ([], [])


def test_malformed_reference_does_not_allocate_an_unbounded_page_range():
    (item,), _ = extract(
        "form", ["1. What is the deadline? (Reference: APL 01-099, pages 4–99999)"]
    )
    assert item["warnings"] and "apl_pages" not in item


@pytest.mark.parametrize("role", ["guide", "apl"])
def test_shared_actors_and_separate_actions_use_one_ledger_block(role):
    sentence = "When asked, plans must notify members, document answers and retain records."
    items, ledger = extract(role, [sentence])
    assert [i["question"] for i in items] == [
        "When asked, plans must notify members",
        "When asked, plans must document answers",
        "When asked, plans must retain records.",
    ]
    assert all(i["warnings"] and quotes([sentence], i) == [sentence] for i in items)
    assert ledger == [dict(page=1, text=sentence, disposition="mapped", numbers=[1, 2, 3])]


def test_repeated_modals_keep_the_most_recent_actor():
    items, _ = extract(
        "guide", ["Plans must respond; contractors shall retain logs; and must archive receipts."]
    )
    assert [i["question"] for i in items] == [
        "Plans must respond",
        "contractors shall retain logs",
        "contractors must archive receipts.",
    ]


def test_cross_page_deadline_and_exception_stay_in_scope():
    pages = [
        "APL 20-100\nPage 1\nPlans may not delay a request beyond",
        "APL 20-100\nPage 2\n14 days unless a longer period is requested.",
    ]
    (item,), ledger = extract("apl", pages)
    assert (
        item["question"]
        == "Plans may not delay a request beyond 14 days unless a longer period is requested."
    )
    assert quotes(pages, item) == [
        "Plans may not delay a request beyond",
        "14 days unless a longer period is requested.",
    ]
    assert [b["numbers"] for b in ledger] == [[], [], [1], [], [], [1]]


def test_lists_keep_shared_scope_and_alternatives_together():
    pages = [
        "Plans are required to:\n • File notices.\n • Confirm receipt.\nPlans must accept one of the following:\n1) A signature; or\n2) A stamp."
    ]
    (a, b, c), ledger = extract("guide", pages)
    assert quotes(pages, a) == ["Plans are required to:", "• File notices."]
    assert quotes(pages, b) == ["Plans are required to:", "• Confirm receipt."]
    assert quotes(pages, c) == [
        "Plans must accept one of the following:",
        "1) A signature; or",
        "2) A stamp.",
    ]
    assert ledger[0]["numbers"] == [1, 2]
    assert all(i["disposition"] == "mapped" for i in ledger)


def test_unmarked_material_remains_visible_without_becoming_a_mandate():
    page = (
        "Policy Guide\nPlans may offer alternatives. Plans should consider other options. "
        "No reports are required to be filed. For example, providers must notify staff. "
        "The report will be available within 2 days."
    )
    items, ledger = extract("guide", [page])
    assert not items and any(b["disposition"] == "unresolved" for b in ledger)
    assert " ".join(b["text"] for b in ledger) == " ".join(page.split())
    assert not any(b["numbers"] for b in ledger)


@pytest.mark.parametrize("role", ["form", "guide"])
def test_a_wrapped_deadline_is_not_a_page_number(role):
    page = (
        "1. When must the plan respond within\n14\nworking days?"
        if role == "form"
        else "A plan must respond within\n14\nworking days."
    )
    (item,), _ = extract(role, [page])
    assert "within 14 working days" in item["question"]
    assert "within\n14\nworking days" in quotes([page], item)[0]


def test_regulatory_links_are_masked_without_changing_source_coordinates():
    page = "Records must be on the portal at https://example.test/?token=example.\n\nPlans must keep logs."
    (a, b), ledger = extract("guide", [page])
    assert "token=example" not in str((a, b, ledger))
    assert quotes([page], b) == ["Plans must keep logs."]
    with pytest.raises(ValueError):
        extract("policy", [page])


def test_edition_boundaries_and_two_declarative_periods_keep_the_parent_scope():
    update = (
        "(Revised April 2028) Permit terms: For all registered offices, "
        "the first term will be nine months and the renewal term will be 3 months."
    )
    pages = ["Earlier procedures are described elsewhere. " + update]
    (first, renewal), ledger = extract("guide", pages)
    assert first["question"].endswith("the first term will be nine months")
    assert renewal["question"].endswith("the renewal term will be 3 months.")
    for item in (first, renewal):
        assert quotes(pages, item) == [update]
        assert "For all registered offices" in item["question"]
    assert [b["numbers"] for b in ledger] == [[], [1, 2]]


def test_list_labels_stay_attached_to_each_alternative_after_a_page_break():
    pages = [
        "Page 8\nFor new bookings, the incoming",
        "Page 9\nOffice must accept a transfer if any of the following applies:\n"
        "1. Dispatch has a copy;\n2.\nAn agent confirms receipt; or\n3. The rider has a receipt.",
    ]
    (item,), ledger = extract("guide", pages)
    assert [s["page"] for s in item["sources"]] == [1, 2, 2, 2, 2]
    assert quotes(pages, item)[2:] == [
        "1. Dispatch has a copy;",
        "2.\nAn agent confirms receipt; or",
        "3. The rider has a receipt.",
    ]
    assert all(b["numbers"] == [1] for b in ledger if not b["text"].startswith("Page"))
    assert "choices" in item["warnings"][0]


def test_footnote_cannot_break_a_cross_page_sentence_and_references_are_not_bullets():
    pages = [
        "Staff must track the forms listed in Table\n2. Agents must provide the following\n"
        "13 For more details see Appendix D.",
        "Page 2\nnotices under sections (a) and\n(b) of Bulletin 6-\n012.",
    ]
    (a, b), ledger = extract("guide", pages)
    assert a["question"].endswith("Table 2.")
    assert b["question"].endswith("sections (a) and (b) of Bulletin 6- 012.")
    assert len(b["sources"]) == 2
    footnote = next(x for x in ledger if x["text"].startswith("13 For more"))
    assert footnote["disposition"] == "context" and not footnote["numbers"]
    assert "".join("".join(b["text"] for b in ledger).split()) == "".join("".join(pages).split())


def test_distinct_deadlines_get_separate_searches_without_erasing_the_full_duty():
    pages = [
        "Staff must respond within two working days for bookings and within 3 hours for cancellations."
    ]
    (item,), _ = extract("guide", pages)
    assert item["question"] == pages[0] and quotes(pages, item) == pages
    assert item["checks"] == [
        "Staff must respond within two working days for bookings.",
        "Staff must respond within 3 hours for cancellations.",
    ]


def test_paired_deadlines_with_a_trailing_exception_keep_the_whole_rule():
    pages = [
        "Staff must respond within two hours for emergencies and within 3 days for routine work "
        "unless delayed by weather."
    ]
    (item,), _ = extract("guide", pages)
    assert item["checks"] == pages


def test_negative_list_parent_does_not_create_duties():
    pages = ["Offices do not have to:\n• Print a receipt.\n• Provide a paper record."]
    items, ledger = extract("guide", pages)
    assert not items and len(ledger) == 3
    assert all(not block["numbers"] for block in ledger)


def test_vignette_advice_and_absence_of_requirement_are_not_mandates():
    pages = [
        "Examples of eligible applicants:\n• An applicant cannot afford a ticket.\n"
        "Staff do not have to print the ticket. Offices should offer a copy.\n"
        "The rule applies only to new bookings."
    ]
    (item,), ledger = extract("guide", pages)
    assert item["question"] == "The rule applies only to new bookings."
    assert all(not b["numbers"] for b in ledger[:-1])


@pytest.mark.parametrize("role", ["guide", "apl"])
def test_direct_prohibition_is_preserved_outside_an_illustration(role):
    pages = ["The operator cannot require a deposit. Staff can not charge a processing fee."]
    items, ledger = extract(role, pages)
    assert [i["question"] for i in items] == [
        "The operator cannot require a deposit.",
        "Staff can not charge a processing fee.",
    ]
    assert all(b["disposition"] == "mapped" for b in ledger)

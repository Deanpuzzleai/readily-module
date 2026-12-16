"""Structured extraction against fixed, untrusted responses, without provider credentials."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import get_ident

import pytest

from readily.assisted_text import enhance
from readily.project_text import extract
from readily.sources import source_text


class Fake:
    def __init__(self, response):
        self.response = response
        self.payloads = []

    def ask(self, task, instructions, payload, schema, *, max_output):
        assert schema["required"] == ["rows", "uncertain"] and max_output <= 6144
        self.payloads.append(payload)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def map(self, fn, windows):
        with ThreadPoolExecutor(max_workers=3) as workers:
            return list(workers.map(fn, windows))


def row(i, *parts, context=()):
    return {"id": i, "context": list(context), "parts": list(parts)}


def apply(role, pages, *rows, uncertain=()):
    before = extract(role, pages)
    inputs = deepcopy(before)
    ai = Fake(dict(rows=list(rows), uncertain=list(uncertain)))
    result = enhance(role, pages, *inputs, ai, lambda *_: None)
    assert inputs == before
    return result


@pytest.mark.parametrize(
    "role,page",
    [
        ("form", "1. Do clerks archive each register?\n(Reference: APL 18-021, page 2)"),
        ("guide", "Clerks must archive each register before the next shift."),
    ],
)
def test_extraction_payload_excludes_prior_links_and_reviewer_metadata(role, page):
    items, blocks = extract(role, [page])
    expected = [[1, items[0]["question"] if role == "form" else blocks[0]["text"]]]
    for row in items + blocks:
        row.update(note="reviewer-only", decision="prior outcome", expected=["answer-key"])
    ai = Fake(dict(rows=[], uncertain=[]))
    enhance(role, [page], items, blocks, ai, lambda *_: None)
    assert ai.payloads == [dict(targets=expected, adjacent=[])]


@pytest.mark.parametrize(
    "page",
    [
        "Crews have a duty to seal containers before dispatch.",
        "Sealing the containers before dispatch is compulsory.",
        "Crews shall seal containers before dispatch.",
    ],
)
def test_guide_review_can_recover_a_duty_regardless_of_local_trigger_words(page):
    items, blocks = extract("guide", [page])
    ai = Fake(dict(rows=[row(1)], uncertain=[]))
    reviewed, ledger, notices = enhance("guide", [page], items, blocks, ai, lambda *_: None)
    assert ai.payloads == [dict(targets=[[1, page]], adjacent=[])]
    assert [r["question"] for r in reviewed] == [page]
    assert ledger[0]["numbers"] == [1] and not notices


def test_form_splits_keep_question_apl_and_all_other_fields():
    pages = [
        "1. Do teams file reports and retain copies?\n(Reference: APL 10-015, pages 3–5)\n"
        "2. Who reviews the records?\n(Reference: APL 10-015, page 6)"
    ]
    (first, second), _ = extract("form", pages)
    items, ledger, notices = apply(
        "form", pages, row(1, "Do teams", "file reports"), row(1, "Do teams", "retain copies?")
    )
    assert items == [
        dict(first, checks=["Do teams file reports", "Do teams retain copies?"]),
        second,
    ]
    assert first["apl_pages"] == [3, 4, 5]
    assert not ledger and not notices


def test_implicit_list_context_joins_the_right_blocks_and_keeps_local_omissions():
    pages = [
        "A plan is expected to:\n• File reports.\n• Log receipts.\nKeep the record.\nTeams must issue a notice."
    ]
    items, ledger, notices = apply(
        "guide", pages, row(3, context=[1]), row(2, context=[1]), row(3, context=[1]), uncertain=[4]
    )
    assert not notices
    assert [b["numbers"] for b in ledger] == [[1, 2], [1], [2], [], [3]]
    assert ledger[3]["disposition"] == "unresolved"
    assert [source_text(pages, span) for span in items[0]["sources"]] == [
        "A plan is expected to:",
        "• File reports.",
    ]
    assert items[2]["question"] == "Teams must issue a notice."


def test_one_block_can_refine_to_multiple_duties_while_retaining_the_shared_scope():
    pages = ["Only when authorized, teams must archive records and certify delivery within 5 days."]
    prefix = "Only when authorized, teams must"
    items, blocks, notices = apply(
        "apl",
        pages,
        row(1, prefix, "archive records"),
        row(1, prefix, "certify delivery within 5 days."),
    )
    assert not notices and blocks[0]["numbers"] == [1, 2]
    assert [i["question"] for i in items] == [
        prefix + " archive records",
        prefix + " certify delivery within 5 days.",
    ]
    assert all(source_text(pages, i["sources"][0]) == pages[0] for i in items)


def test_multi_page_continuation_and_invalid_ids_have_distinct_outcomes():
    pages = [
        "Plans are expected to process requests within",
        "five days.\nStaff should check records.",
    ]
    items, ledger, notices = apply(
        "guide",
        pages,
        row(1, context=[2]),
        row(3, context=[900]),
        row(True),
        row(3, "five days.", context=[2]),
    )
    assert len(items) == 1 and notices
    assert [s["page"] for s in items[0]["sources"]] == [1, 2]
    assert [b["numbers"] for b in ledger] == [[1], [1], []]


def test_valid_but_truncated_candidate_keeps_original_including_exception():
    pages = [
        "The provider is expected to send a receipt within 72 hours unless the member opts out."
    ]
    items, ledger, notices = apply("guide", pages, row(1, "send a receipt"))
    assert [item["question"] for item in items] == pages
    assert ledger[0]["numbers"] == [1]
    assert any("full source" in m for m in notices)


def test_no_invented_words_dropped_deadlines_or_cross_question_text():
    pages = [
        "1. Do teams retain records and file reports within 14 days?\n2. Who prepares invoices?"
    ]
    items, _, notices = apply(
        "form",
        pages,
        row(1, "Do teams", "retain records"),
        row(1, "Do teams", "file reports"),
        row(1, "file reports within 7 days"),
        row(1, "Who prepares invoices?", context=[2]),
        row(1, "reports", "retain"),
        row(1, "cords"),
    )
    assert notices and items[0]["checks"] == [items[0]["question"]]


@pytest.mark.parametrize(
    "error", [ValueError("incomplete JSON"), RuntimeError("private service error"), {"rows": None}]
)
def test_failed_batch_falls_back_without_losing_source_or_ledger(error):
    pages = ["Plans must not disclose information unless the member consents."]
    source = extract("guide", pages)
    items, blocks, notices = enhance("guide", pages, *source, Fake(error), lambda *_: None)
    assert (items, blocks) == source and notices
    assert str(error) not in str(notices)


def test_large_inputs_are_batched_and_progress_never_runs_on_a_pool_thread():
    pages = ["\n".join(f"Staff may choose option {i}." for i in range(16))] * 148
    local = extract("guide", pages)
    ai = Fake({"rows": [], "uncertain": []})
    owner, updates = get_ident(), []

    def report(done, total):
        assert get_ident() == owner
        updates.append((done, total))

    items, blocks, notices = enhance("guide", pages, *local, ai, report)
    assert (items, blocks) == local and not notices
    assert 1 < len(ai.payloads) < 120
    assert updates[-1] == (len(ai.payloads), len(ai.payloads))
    assert sorted(i for payload in ai.payloads for i, _ in payload["targets"]) == list(
        range(1, len(blocks) + 1)
    )


def test_advisory_list_and_illustration_remain_readable_without_becoming_duties():
    pages = [
        "The office strongly encourages sites to use these resources:\n"
        "• A transit desk.\n• A telephone service.\n"
        "For example, callers must show a reservation to use one local service.\n"
        "Agents should use the standard form."
    ]
    items, ledger, _ = apply(
        "guide", pages, row(2, context=[1]), row(3, context=[1]), row(4), row(5)
    )
    assert not items and all(not b["numbers"] for b in ledger)
    assert "".join("".join(b["text"] for b in ledger).split()) == "".join(pages[0].split())


def test_ai_cannot_replace_a_condition_group_with_an_orphan_parent_or_separate_options():
    pages = ["Sites must accept either of the following:\n1. A permit; or\n2. A signed statement."]
    items, ledger, _ = apply("guide", pages, row(1), row(2), row(3, context=[1]))
    assert len(items) == 1 and len(items[0]["sources"]) == 3
    assert all(b["numbers"] == [1] for b in ledger)


def test_context_cannot_collapse_distinct_local_terms():
    pages = [
        "A notice follows. (Updated May 2027) Standard term is 3 days and renewal term is 2 days."
    ]
    items, ledger, _ = apply("guide", pages, row(2, context=[1]))
    assert len(items) == 2 and ledger[1]["numbers"] == [1, 2]


def test_a_description_of_inability_is_not_a_rule_even_when_selected():
    pages = [
        "Staff cannot require a receipt. The desk offers help for those who cannot print one.\n"
        "Examples of eligible visitors:\n• A visitor cannot afford a ticket."
    ]
    items, ledger, _ = apply("guide", pages, row(1), row(2), row(4))
    assert [r["question"] for r in items] == ["Staff cannot require a receipt."]
    assert not ledger[-1]["numbers"]


@pytest.mark.parametrize(
    ("source", "first", "lead", "second"),
    [
        (
            "Staff must not export files and print records.",
            "Staff must not export files",
            "Staff must",
            "print records.",
        ),
        (
            "Staff must not export files and notify visitors.",
            "Staff must not export files",
            "Staff must",
            "notify visitors.",
        ),
        (
            "Staff must accept either a form or a receipt.",
            "Staff must accept either a form",
            "Staff must accept",
            "or a receipt.",
        ),
    ],
)
def test_collective_word_coverage_cannot_override_negation_or_alternatives(
    source, first, lead, second
):
    items, ledger, notices = apply("guide", [source], row(1, first), row(1, lead, second))
    assert [i["question"] for i in items] == [source]
    assert ledger[0]["numbers"] == [1] and notices


@pytest.mark.parametrize("role", ["form", "guide"])
def test_split_cannot_drop_repeated_words_from_a_second_clause(role):
    text = "Staff must not export files while vendors must not print records"
    pages = [f"1. {text}?" if role == "form" else text + "."]
    original, _ = extract(role, pages)
    items, _, notices = apply(
        role,
        pages,
        row(1, "Staff must not export files"),
        row(1, "while vendors must", "print records"),
    )
    assert [i["checks"] for i in items] == [i["checks"] for i in original]
    assert len(items) == 1 and notices


def test_preserves_a_valid_split_when_both_actions_retain_the_prohibition():
    source = "Staff must not export files and print records."
    first = "Staff must not export files"
    items, ledger, _ = apply(
        "guide", [source], row(1, first), row(1, "Staff must not", "print records.")
    )
    assert [i["question"] for i in items] == [first, "Staff must not print records."]
    assert ledger[0]["numbers"] == [1, 2]

"""Read-only SDK observations preserve PDF coordinates and project boundaries."""

import json
import sqlite3

import pytest

from readily.agent_tools import read_context, search
from readily.project_index import chunks
from readily.project_store import SCHEMA


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    yield connection
    connection.close()


def policy(db, doc, *pages, eligible=True):
    meta = dict(
        role="policy",
        eligible=eligible,
        title="Transactions",
        code=doc,
        document=doc,
        total_pages=len(pages),
        revised=None,
    )
    db.execute(
        "INSERT INTO files(id,role,name,sha,size,meta) VALUES (?, 'policy', ?, ?, 0, ?)",
        (doc, doc, doc, json.dumps(meta)),
    )
    for n, text in enumerate(pages, 1):
        db.execute("INSERT INTO pages VALUES (?,?,?)", (doc, n, text))
    if eligible:
        list(chunks(db, meta, pages))


def anchor(db, doc, n, term):
    text, pages = db.execute(
        "SELECT text, (SELECT count(*) FROM pages WHERE doc=?) FROM pages WHERE doc=? AND page=?",
        (doc, doc, n),
    ).fetchone()
    a = text.index(term)
    b = a + len(term)
    return dict(
        id=f"{doc}.{n}.{a}.{b}",
        document=doc,
        page=n,
        total_pages=pages,
        start=a,
        end=b,
        quote=term,
    )


def extract(db, ids):
    assert len(set(ids)) == len(ids) <= 6
    result = []
    for identity in ids:
        doc, n, a, b = identity.split(".")
        text = db.execute(
            "SELECT text FROM pages WHERE doc=? AND page=?", (doc, int(n))
        ).fetchone()[0]
        assert 0 <= int(a) < int(b) <= len(text)
        result.append(text[int(a) : int(b)])
    return result


def test_read_list_context_does_not_spend_slots_on_numbers(db):
    items = [f"{i}. Move shelf number {i} to storage;" for i in range(1, 13)]
    policy(db, "book", "Specific actions:\n" + "\n".join(items))
    row = anchor(db, "book", 1, items[-1])
    snippets = extract(db, read_context(db, [row], 1))
    assert all(any(item in s for s in snippets) for item in items[:-1])
    assert "Specific actions:" in snippets[0]
    assert all(len(s) > 10 for s in snippets)


def test_read_cross_page_preserves_sides_and_filters_running_header(db):
    policy(
        db,
        "a",
        "Prior condition.",
        "The employee may apply if",
        "Page 3 of 3 Staff leave Revised Date: 01/01/2024\nthe manager has issued written approval.",
    )
    row = anchor(db, "a", 2, "The employee may apply if")
    ids = read_context(db, [row], 1)
    assert extract(db, ids) == [
        "Prior condition.",
        "the manager has issued written approval.",
    ]
    observed = anchor(db, "a", 1, "Prior condition.")
    assert read_context(db, [row, observed], 1) == ids[1:]


def test_exact_search_is_first_and_hints_preserve_table_cells(db):
    table = "Standard\nDelivery (Inv Code\n345)\nExpress\nDelivery (Inv Code\n678)"
    policy(db, "a", "Invoice codes for domestic orders.")
    policy(db, "b", table)
    policy(db, "c", "Invoice codes for imports.", eligible=False)
    hits = search(db, [], "invoice codes", 0)
    assert hits[0].startswith("a.")
    assert extract(db, hits) == ["Invoice codes for domestic orders.", table]
    assert extract(db, search(db, [], "0345", 0)) == [table]
    assert search(db, [], "X-0345", 0) == []
    assert search(db, [], "1.0345", 0) == []
    db.execute("PRAGMA query_only=ON")
    assert extract(db, search(db, [], "invoice codes", 0))[-1] == table


def test_within_requires_a_real_id_and_cannot_expand_to_a_second_document(db):
    policy(db, "a", "Read the logbook. File the original receipt.")
    policy(db, "b", "Lost receipts are replaced by the cashier.")
    row = anchor(db, "a", 1, "Read the logbook.")
    assert extract(db, search(db, [row], "receipt", 1)) == ["File the original receipt."]
    for invalid in (-1, 2, "a", False, 0.0):
        with pytest.raises(ValueError):
            search(db, [row], "receipt", invalid)
        with pytest.raises(ValueError):
            read_context(db, [row], invalid)
    with pytest.raises(ValueError):
        read_context(db, [row], 0)
    assert search(db, [row], "logbook", 1) == []


def test_read_context_filters_ineligible_even_for_forged_anchor(db):
    policy(db, "a", "Original policy. Private page.", eligible=False)
    row = anchor(db, "a", 1, "Original policy.")
    with pytest.raises(ValueError):
        read_context(db, [row], 1)


def test_numeric_code_spelling_stays_exact_if_available(db):
    policy(db, "a", "Postal zone 0345 requires dispatch.")
    policy(db, "b", "Invoice category 345 requires approval.")
    assert extract(db, search(db, [], "0345", 0)) == ["Postal zone 0345 requires dispatch."]


def test_search_ranks_body_before_title_and_keeps_roman_markers(db):
    fallback = "ii.\nReview each order."
    policy(db, "a", fallback)
    clause = "iii.\nRecord all declined transactions."
    policy(db, "b", clause + " Transactions may settle overnight.")
    hits = extract(db, search(db, [], "declined transactions", 0))
    assert hits == [clause, "Transactions may settle overnight.", fallback]
    assert extract(db, read_context(db, [anchor(db, "b", 1, hits[1])], 1)) == [clause]


def test_search_attaches_each_line_label_to_the_following_item(db):
    items = ["i.\nCollect forms.", "ii.\nVerify signatures.", "iii.\nFile copies."]
    policy(db, "a", "\n".join(items))
    assert extract(db, search(db, [], "verify signatures", 0)) == [items[1]]
    assert extract(db, search(db, [], "collect", 0)) == [items[0]]


def test_search_preserves_trigger_and_continuation_without_replaying_them(db):
    rule = "Submit the refund request."
    limit = "However, manager approval is required for cash."
    policy(db, "a", f"Record the sale. {rule}\n{limit}")
    expected = [f"{rule}\n{limit}"]
    assert extract(db, search(db, [], "refund request", 0)) == expected
    assert extract(db, search(db, [], "manager approval", 0)) == expected
    pool = [anchor(db, "a", 1, term) for term in (limit, rule)]
    assert search(db, pool, "manager approval", 1) == []


def test_context_skips_fully_observed_lists_but_preserves_missing_items(db):
    items = ["1. Sort boxes.", "2. Label boxes.", "3. Ship boxes."]
    policy(db, "a", "\n".join(items))
    pool = [anchor(db, "a", 1, term) for term in reversed(items)]
    assert read_context(db, pool, 1) == []
    assert extract(db, read_context(db, pool[::2], 1)) == ["\n".join(items)]

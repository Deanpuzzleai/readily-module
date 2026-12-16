"""Local ranking against tiny uploaded projects. No cloud or prepared results."""

import sqlite3
from contextlib import closing

from readily import embeddings
from readily.project_index import Search, chunks
from readily.project_store import SCHEMA
from readily.sources import encode


def collect(pages, checks, model=None):
    item = {
        "question": " ".join(checks),
        "checks": [{"id": str(i), "text": s} for i, s in enumerate(checks)],
    }
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        meta = dict(
            document="doc",
            role="policy",
            eligible=True,
            code="AB.0010",
            title="Rules",
            total_pages=len(pages),
            revised=None,
        )
        db.execute(
            "INSERT INTO files(id,role,name,sha,size,meta) VALUES('doc','policy','example.pdf','x',1,?)",
            (encode(meta),),
        )
        for i, text in enumerate(pages, 1):
            db.execute("INSERT INTO pages VALUES('doc',?,?)", (i, text))
        list(chunks(db, meta, pages))
        result = Search(db, reranker=model).review(item)
        for e in result["evidence"]:
            assert e["quote"] == pages[e["page"] - 1][e["start"] : e["end"]]
            assert e["id"] == f"doc.{e['page']}.{e['start']}.{e['end']}"
        return result["evidence"]


def test_index_encodes_policy_identity_and_invalidates_vectors_on_format_change(monkeypatch):
    doc = {"code": "DD.1234", "title": "Care services"}
    text = embeddings.passage_input(doc, {"text": "  Receive care. "})
    assert text == "title: DD.1234 Care services | text: Receive care."
    assert embeddings.query_input("Receive care.") == "task: search result | query: Receive care."
    key = embeddings.vector_key(text)
    monkeypatch.setattr(embeddings, "FORMAT", "changed")
    assert embeddings.vector_key(text) != key


def test_single_shared_topic_and_numbered_labels_are_insufficient():
    rows = collect(
        ["2.\nAppeal department. Staff must retain contracts for 15 days."],
        [
            "Appeal letters must explain denial reasons within 2 days.",
            "Appeal notices must contain signatures within 15 days.",
        ],
    )
    assert not rows


def test_multiple_checks_find_different_spans_on_one_page():
    rows = collect(
        ["The appeal notice must explain denial reasons. Appeal records require two signatures."],
        ["Appeal notice must explain denial reasons.", "Appeal records require two signatures."],
    )
    assert {r["quote"]: r["checks"] for r in rows} == {
        "The appeal notice must explain denial reasons.": ["0"],
        "Appeal records require two signatures.": ["1"],
    }


def test_following_exception_preserves_the_subject_and_exact_offsets():
    text = "🗎\nClaims must be reviewed within 14 days.\nHowever, urgent cases require immediate review."
    rows = collect([text], ["Claims must be reviewed within fourteen days."])
    assert any(e["role"] == "qualification" and "14 days.\nHowever" in e["quote"] for e in rows)
    assert any(e["role"] == "relevant" for e in rows)


def test_shared_subject_and_duration_both_matter_in_local_search():
    rows = collect(
        [
            "Post-service review within fourteen (14) days.",
            "Client records must be filed in 14 days.",
        ],
        ["Review retrospective requests within 14 days."],
    )
    assert [e["page"] for e in rows] == [1]


def test_model_is_bounded_and_cannot_replace_a_strong_numeric_match():
    class Model:
        seen = []

        def score(self, q, texts):
            self.seen.extend(texts)
            return [1e6 if "optional" in t else -1e6 for t in texts]

    m = Model()
    rows = collect(
        [
            "Requests require written notification within 24 hours.",
            "Requests require written notification within 48 hours for optional services.",
            "An unrelated request.",
        ],
        ["Requests require written notification within 24 hours."],
        m,
    )
    assert m.seen and rows[0]["page"] == 1 and all(e["page"] != 3 for e in rows)


def test_no_search_terms_yield_no_evidence():
    assert collect(["Text for the plan."], ["The plan."]) == []


def test_shared_topic_does_not_cross_link_distinct_conditions_and_clocks():
    checks = [
        "Initial appeals require notice within 48 hours.",
        "Routine appeals require notice within 90 days.",
    ]
    rows = collect([" ".join(checks)], checks)
    assert {r["quote"]: r["checks"] for r in rows} == {checks[0]: ["0"], checks[1]: ["1"]}

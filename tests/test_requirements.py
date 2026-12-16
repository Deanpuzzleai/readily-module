"""Synthetic source checks exercise the hosted search planner without provider calls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from readily.assisted import investigate
from readily.project_index import chunks
from readily.project_store import SCHEMA, connect
from readily.sources import encode

INTRO = "Once notified, staff must"
QUESTION = INTRO + " record the request and send the receipt within four days."
CHECK = dict(id="a", text=QUESTION)
ENTRY = dict(id="b", text="Include the transaction number.", sourcePages=[3])


@pytest.mark.parametrize("invalid", [False, True])
def test_expansion_can_add_search_terms_but_never_change_source_checks(tmp_path, invalid):
    item = dict(
        question=QUESTION,
        checks=[CHECK, ENTRY],
        source=[dict(id="anchor", quote=QUESTION)],
    )
    plan = dict(
        alternative="log a request",
        competing="delivery delay",
        facets=["record receipts", True if invalid else "retain duplicate"],
    )
    ai = SimpleNamespace(
        sdk_review=True,
        model_for=lambda task: "test",
        ask=Mock(return_value=plan),
        investigate=lambda case: case.answer(
            dict(
                passages=[],
                concerns=[],
                unlinked=list(range(1, len(case.item["checks"]) + 1)),
            )
        ),
    )
    text = "Staff record the request upon notification."
    meta = dict(
        document="p",
        role="policy",
        code="p",
        title="Records",
        total_pages=1,
        revised=None,
        eligible=True,
    )
    with connect(tmp_path, create=True) as db:
        db.executescript(SCHEMA)
        db.execute(
            "INSERT INTO files(id,role,name,sha,size,meta) VALUES(?,?,?,?,?,?)",
            ("p", "policy", "p", "p", 0, encode(meta)),
        )
        db.execute("INSERT INTO pages VALUES(?,?,?)", ("p", 1, text))
        list(chunks(db, meta, [text]))
        vectors = SimpleNamespace(find=Mock(return_value=[]))
        result = investigate(db, item, ai, vectors, None, {})
    assert item["checks"] == [CHECK, ENTRY] and result["source"] == item["source"]
    ai.ask.assert_called_once()
    assert ai.ask.call_args.args[2]["checks"] == [[1, QUESTION], [2, ENTRY["text"]]]
    calls = [c.args[0] for c in vectors.find.call_args_list]
    assert calls == [
        QUESTION,
        ENTRY["text"],
        plan["alternative"],
        plan["competing"],
        "record receipts",
        *([] if invalid else ["retain duplicate"]),
    ]
    assert result["checks"] == item["checks"]
    trace = result["analysis"]["trace"]
    assert "record receipts" not in encode(result)
    assert trace["unlinkedChecks"] == ["a", "b"]
    assert trace["rejected"] == (["facet"] if invalid else [])
    assert result["analysis"]["status"] == ("partial" if invalid else "complete")


@pytest.mark.parametrize(
    "wording",
    [
        "After arrival, crews must inspect doors and seal windows.",
        "Officers must not copy or disclose entries and must report any breach.",
        "Does the depot issue a badge and call a supervisor if an ID is missing?",
    ],
)
def test_planner_cannot_rewrite_scope_or_polarity(tmp_path, wording):
    checks = [dict(id="original", text=wording)]
    item = dict(question=wording, checks=checks, source=[])
    ai = SimpleNamespace(
        sdk_review=True,
        ask=lambda *a, **k: dict(
            alternative="open doors",
            competing="entry restriction",
            facets=["copy entries", "issue badges", "file notices", "excess searches"],
        ),
    )
    vectors = SimpleNamespace(find=Mock(return_value=[]))
    with connect(tmp_path, create=True) as db:
        db.executescript(SCHEMA)
        result = investigate(db, item, ai, vectors, None, {})
    assert result["checks"] == [dict(id="original", text=wording)]
    assert result["question"] == wording and not result["evidence"]
    queries = [c.args[0] for c in vectors.find.call_args_list]
    assert queries[0] == wording and "excess searches" not in queries
    assert "copy entries" in queries and "copy entries" not in encode(result)

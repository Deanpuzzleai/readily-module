"""Offline evidence investigation against an isolated policy index."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from readily.assisted import (
    Vectors,
    _fused,
    _rerank,
    candidates,
    compare,
    investigate,
    investigate_all,
    select,
)
from readily.project_index import chunks, match_terms
from readily.project_store import SCHEMA, connect
from readily.project_worker import verify
from readily.sources import encode


def test_query_normalization_preserves_terms_and_duration():
    terms = match_terms("Does the P&P include cargo inspection within fourteen days?")
    assert {"cargo inspection", "14 days"} <= set(terms)
    assert terms == match_terms("Cargo inspection within 14 days?")


def test_slow_reader_does_not_block_refilling_workers_or_change_order(index, monkeypatch):
    from threading import Event

    third = Event()

    def fake(db, item, *args, query_pool):
        if item == 0:
            assert third.wait(timeout=5)
        if item == 2:
            third.set()
        return item

    monkeypatch.setattr("readily.assisted.investigate", fake)
    tasks = [("forms", n) for n in range(12)]
    assert (
        list(investigate_all(index, tasks, SimpleNamespace(review_workers=2), None, None, {}))
        == tasks
    )


def test_openai_job_can_run_twelve_readers_and_publish_in_order(index, monkeypatch):
    from threading import Barrier

    from readily.openai_review import OpenAIReview
    from readily.request_cache import CachedReview

    monkeypatch.setenv("READILY_REVIEW_WORKERS", "12")
    monkeypatch.delenv("READILY_MICROBATCH", raising=False)
    review = CachedReview(OpenAIReview(Mock(), "test-key", client=Mock()))
    ready = Barrier(12, timeout=5)

    def fake(db, item, *args, query_pool):
        ready.wait()
        return item

    monkeypatch.setattr("readily.assisted.investigate", fake)
    tasks = [("forms", n) for n in range(12)]
    assert list(investigate_all(index, tasks, review, None, None, {})) == tasks


def test_ranking_failure_discards_incomplete_order_and_keeps_review(index):
    item = dict(ITEM, checks=[*ITEM["checks"], dict(id="q2", text="retain records")])
    answers = {
        "expand": {"alternative": "reservation notice", "competing": "storm closure"},
        "select": {"passages": [dict(id=1, checks=[1])]},
        "contrast": {"concerns": []},
    }
    ai = SimpleNamespace(ask=lambda task, *args, **kwargs: answers[task])
    vectors = SimpleNamespace(find=lambda _: [("doc", page) for page in (1, 2, 3)])
    ranker = SimpleNamespace(name="test", score=Mock(side_effect=[[0.1, 0.4, 0.9], RuntimeError()]))
    with connect(index) as db:
        baseline = investigate(db, item, ai, vectors, None, {})
        result = investigate(db, item, ai, vectors, ranker, {})
    details = result["analysis"]
    trace = details["trace"]
    assert ranker.score.call_count == 2
    assert trace["rankingModel"] == "test" and trace["ordering"] == "hybrid"
    assert trace["fallback"] == ["rerank"] and "hybrid search order" in details["note"]
    assert trace["presented"] == baseline["analysis"]["trace"]["presented"]
    assert result["evidence"] == baseline["evidence"] and result["evidence"]


def test_query_waves_preserve_rank_order_and_isolate_one_failure(index):
    from threading import Event

    item = dict(ITEM, checks=[*ITEM["checks"], dict(id="q2", text="retain records")])
    expansion = {"alternative": "reservation notice", "competing": "storm closure"}
    requests = []

    def ask(task, instructions, payload, *args, **kwargs):
        requests.append(encode(payload))
        if task == "expand":
            return expansion
        if task == "select":
            return {"passages": [dict(id=1, checks=[1])]}
        return {"concerns": []}

    def hits(text):
        if text == "reservation notice":
            raise ValueError("one query unavailable")
        return [("doc", {"retain records": 2, "storm closure": 3}.get(text, 1))]

    ai = SimpleNamespace(ask=ask, review_workers=1)
    with connect(index) as db:
        serial = investigate(db, item, ai, SimpleNamespace(find=hits), None, {})
    original_inputs = requests.copy()
    requests.clear()
    conditions, rewrites = Event(), Event()

    def reversed_hits(text):
        if text == QUESTION:
            assert conditions.wait(3)
        if text == "retain records":
            conditions.set()
        if text == "reservation notice":
            assert rewrites.wait(3)
        if text == "storm closure":
            rewrites.set()
        return hits(text)

    [(kind, result)] = investigate_all(
        index, [("forms", item)], ai, SimpleNamespace(find=reversed_hits), None, {}
    )
    assert kind == "forms" and requests == original_inputs
    for row in (serial, result):
        trace = row["analysis"]["trace"]
        assert trace["fallback"] == ["semantic_search"]
        assert [c["kind"] for c in trace["channels"]] == [
            "original",
            "check",
            "alternative",
            "competing",
        ]
        trace.pop("elapsedMs")
    assert result == serial


def test_only_adjacent_duties_in_the_same_source_section_can_share_a_reader():
    from readily.assisted import _groups

    def guide(key, section, page):
        return "guides", dict(
            section=section, checks=[dict(id=key)], source=[dict(document="guide", page=page)]
        )

    tasks = [
        guide("a", "one", 1),
        ("forms", ITEM),
        guide("b", "one", 1),
        guide("c", "two", 1),
        guide("d", "two", 2),
        guide("e", "three", 2),
    ]
    assert [[i for i, row in g] for g in _groups(tasks, True)] == [[1], [0, 2], [3], [4], [5]]
    assert all(len(g) == 1 for g in _groups(tasks, False))


def test_sibling_passages_survive_while_contained_crops_share_one_citation():
    from readily.assisted import _distinct_ranges

    base = dict(id="a", document="policy", page=1, start=8, end=12, checks=["q1"])
    other = dict(base, id="b", start=50, end=70, checks=["q2"])
    longer = dict(base, id="c", start=3, end=24, checks=["q3"])
    separate = dict(base, id="d", page=2)
    assert _distinct_ranges([base, other, longer, separate]) == [
        dict(longer, checks=["q1", "q3"]),
        other,
        separate,
    ]


QUESTION = "Do staff send booking notices within 2 days?"
ITEM = {"question": QUESTION, "checks": [{"id": "q1", "text": QUESTION}]}
POOL = [
    dict(id="a", quote="Staff send booking notices within 2 days.", role="relevant"),
    dict(id="b", quote="Branches send booking notices within 4 days.", role="relevant"),
]
CONCERN = dict(
    id=2,
    compare=1,
    kind="difference",
    term="within 4 days",
    counterpart="within 2 days",
)
GROUND_REASON = "Compare “within 4 days” with “within 2 days”."


def linked():
    return [dict(entry, checks=["q1"]) for entry in POOL]


def test_multi_page_comparison_requires_an_actual_regulatory_anchor():
    source = [
        dict(id="p1", quote="Staff send notices"),
        dict(id="p2", quote="within 2 days."),
    ]
    answer = dict(concerns=[dict(CONCERN, compare=0)])
    errors = []
    _, pairs = compare(dict(ITEM, source=source), linked(), answer, errors)
    assert not errors and pairs[0]["sourceId"] == "p2"
    kept, pairs = compare(dict(ITEM, source=source[:1]), linked(), answer, errors)
    assert kept == linked() and not pairs and errors == ["ungrounded_source"]


def test_source_first_order_still_requires_both_terms_verbatim():
    flipped = dict(CONCERN, id=0, compare=2, term="within 2 days", counterpart="within 4 days")
    errors = []
    _, pairs = compare(ITEM, linked(), dict(concerns=[flipped]), errors)
    assert not errors and pairs[0]["reason"] == GROUND_REASON
    flipped["term"] = "a few days"
    assert compare(ITEM, linked(), dict(concerns=[flipped]), errors)[1] == []
    assert errors == ["ungrounded_terms"]


def test_keyword_is_neither_necessary_nor_sufficient_for_a_comparison():
    pool = [
        *linked(),
        dict(
            id="c",
            quote="However, dispatch also records the date.",
            role="relevant",
            checks=["q1"],
        ),
    ]
    errors = []
    selected, flags = compare(ITEM, pool, dict(concerns=[CONCERN]), errors)
    assert not errors and len(flags) == 1
    assert flags[0]["evidence"] == ["b"] and flags[0]["compare"] == "a"
    assert selected[2]["role"] == "relevant"


def test_comparison_cannot_add_a_passage_or_a_quote_even_for_a_single_check():
    errors = []
    answer = dict(passages=[dict(id=1, checks=[1, 1], quote="fabrication")], concerns=[CONCERN])
    selected = select(ITEM, POOL, answer, errors)
    assert selected == linked()[:1] and not errors
    assert compare(ITEM, selected, answer, errors) == (selected, [])
    assert errors == ["concern_id"]
    reversed_pair = dict(
        CONCERN, id=1, compare=2, term="within 2 days", counterpart="within 4 days"
    )
    kept, flags = compare(ITEM, linked(), dict(concerns=[CONCERN, reversed_pair]), [])
    assert kept[1]["role"] == "qualification" and POOL[1]["role"] == "relevant"
    assert flags == [dict(evidence=["b"], compare="a", kind="difference", reason=GROUND_REASON)]


def test_compound_question_never_guesses_a_missing_check_or_links_to_unknown_ids():
    item = dict(ITEM, checks=[*ITEM["checks"], {"id": "q2", "text": "Who confirms receipt?"}])
    rows = [
        dict(id=i, checks=links)
        for i, links in [(1, [2]), (True, [1]), (9, [1]), (2, [False]), (2, [3])]
    ]
    errors = []
    assert select(item, POOL, dict(passages=rows), errors) == [dict(POOL[0], checks=["q2"])]
    assert len(errors) == 4


def test_repeated_passage_ids_union_valid_check_links():
    item = dict(ITEM, checks=[*ITEM["checks"], {"id": "q2", "text": "Who sends the notice?"}])
    rows = [dict(id=1, checks=[1]), dict(id=1, checks=[2]), dict(id=1, checks=[2])]
    assert select(item, POOL, dict(passages=rows), []) == [dict(POOL[0], checks=["q1", "q2"])]


def test_distinct_checks_and_silence_do_not_become_conflicts_even_when_ids_exist():
    pool = linked()
    pool[1]["checks"] = ["q2"]
    errors = []
    answer = dict(concerns=[CONCERN, dict(CONCERN, term="No policy mentions notices")])
    assert compare(ITEM, pool, answer, errors) == (pool, [])
    assert errors == ["different_checks", "ungrounded_terms"]
    with pytest.raises(ValueError):
        compare(ITEM, pool, dict(concerns=None), [])


@pytest.mark.parametrize(
    "override",
    [
        dict(id=0),
        dict(compare=True),
        dict(compare=2),
        dict(compare=9),
        dict(kind="decision"),
        dict(term="The clause mentions 17 days."),
        dict(counterpart="The procedure is not compliant."),
        dict(counterpart="See https://example.invalid/?token=secret"),
        dict(counterpart="silent on this point"),
        dict(term="within 2 days", counterpart="within 4 days"),
        dict(term="booking notices", counterpart="booking notices"),
    ],
)
def test_invalid_concerns_cannot_introduce_a_policy_citation(override):
    answer = dict(concerns=[dict(CONCERN, **override)])
    errors = []
    assert compare(ITEM, linked(), answer, errors) == (linked(), [])
    assert len(errors) == 1


def test_dense_ranking_scores_chunks_before_page_deduplication_and_skips_failed_vectors(
    tmp_path,
):
    ai = SimpleNamespace(
        budget=SimpleNamespace(capped=False),
        vector=Mock(
            side_effect=[
                np.array([0.0, 1.0]),
                np.array([1.0, 0.0]),
                RuntimeError(),
                np.array([1.0, 0.0]),
            ]
        ),
        map=lambda fn, values, workers: list(map(fn, values)),
    )
    keys = [(("doc", 1), "a"), (("doc", 2), "b"), (("doc", 2), "a"), (("doc", 3), "c")]
    with connect(tmp_path, create=True) as db:
        vectors = Vectors(db, keys, dict(a="first", b="second", c="third"), ai, lambda *_: None)
        assert db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 2
    assert vectors.missing == 1
    assert vectors.find("a query") == [("doc", 2), ("doc", 1)]
    assert ai.vector.call_count == 4


@pytest.fixture
def index(tmp_path):
    pages = [
        POOL[0]["quote"],
        "The desk retains records.",
        "A storm closure suspends branch dispatch.",
    ]
    with connect(tmp_path, create=True) as db:
        db.executescript(SCHEMA)
        meta = dict(
            document="doc",
            role="policy",
            eligible=True,
            code="OP.0012",
            title="Dispatch",
            total_pages=len(pages),
            revised=None,
        )
        db.execute(
            "INSERT INTO files(id,role,name,sha,size,meta) VALUES('doc','policy','policy.pdf','hash',1,?)",
            (encode(meta),),
        )
        db.executemany("INSERT INTO pages VALUES('doc',?,?)", enumerate(pages, 1))
        list(chunks(db, meta, pages))
    return tmp_path


def test_renumbering_and_private_annotations_cannot_change_model_or_search_inputs(
    index,
):
    def capture(item):
        calls = []

        def answer(task, instructions, payload, schema, **options):
            calls.append((task, instructions, encode(payload), schema, options))
            if task == "expand":
                return dict(alternative="booking confirmation", competing="delay in dispatch")
            if task == "select":
                return dict(passages=[dict(id=1, checks=[1])])
            return dict(concerns=[])

        vectors = SimpleNamespace(find=Mock(return_value=[]))
        with connect(index) as db:
            result = investigate(db, item, SimpleNamespace(ask=answer), vectors, None, {})
        assert [c[0] for c in calls] == ["expand", "select", "contrast"]
        return (
            calls,
            vectors.find.call_args_list,
            result["analysis"]["trace"]["selected"],
        )

    baseline = capture(ITEM)
    altered = dict(
        ITEM,
        number=831,
        checks=[dict(id="other-id", text=QUESTION)],
        decision="reviewer-only",
        note="analyst note about a different procedure",
        expected=["unrelated.pdf"],
        selected=["private-selection"],
    )
    assert capture(altered) == baseline


def test_competing_search_and_two_pages_later_exception_survive_dense_search_failure(
    index,
):
    def answer(task, instructions, payload, schema, **_):
        if task == "expand":
            assert payload["initial"] and all(entry[1] != 3 for entry in payload["initial"])
            return dict(alternative="reservation notice", competing="suspends branch dispatch")
        ids = {row[2]: row[0] for row in payload["passages"]}
        if task == "select":
            assert "concerns" not in schema["properties"]
            return dict(passages=[dict(id=ids[n], checks=[1]) for n in (1, 3)])
        assert task == "contrast" and "passages" not in schema["properties"]
        return dict(
            concerns=[
                dict(
                    id=ids[3],
                    compare=ids[1],
                    kind="exception",
                    term="storm closure suspends branch dispatch",
                    counterpart="send booking notices",
                )
            ],
        )

    vectors = SimpleNamespace(find=Mock(side_effect=RuntimeError("missing vector")))
    with connect(index) as db:
        result = investigate(db, ITEM, SimpleNamespace(ask=answer), vectors, None, {})
        verify(db, result)
    assert vectors.find.call_count == 3
    assert result["analysis"]["status"] == "partial" and result["analysis"]["followUp"]
    assert [e["page"] for e in result["evidence"]] == [1, 3]
    flag = result["analysis"]["conflicts"][0]
    assert flag["evidence"] == [result["evidence"][1]["id"]]
    assert flag["compare"] == result["evidence"][0]["id"]


def test_comparison_can_reach_a_specific_letter_clause_outside_the_short_question(
    index,
):
    question = "When do staff send booking notices?"
    rule = "Staff must send notices within five days of receipt."
    sources = [
        dict(
            id="f",
            document="form_a",
            role="source",
            quote=question,
            code="Form",
            page=1,
        ),
        dict(
            id="r",
            document="apl_b",
            role="source",
            quote="Other rule. " + rule,
            code="Letter",
            page=3,
        ),
    ]
    item = dict(
        question=question,
        checks=[dict(id="notice", text=question)],
        source=sources,
        regulatoryContext=[rule],
    )

    def answer(task, instructions, payload, schema, **options):
        if task == "expand":
            assert payload["regulatoryContext"] == [rule]
            return dict(alternative="reservation confirmation", competing="delayed notice")
        if task == "select":
            assert "regulatoryContext" not in payload and rule not in encode(payload)
            first = next(row[0] for row in payload["passages"] if row[2] == 1)
            return dict(passages=[dict(id=first, checks=[1])])
        assert task == "contrast"
        assert payload["regulations"] == [[-1, "Letter", 3, rule]]
        assert len(payload["passages"]) == 1
        return dict(
            concerns=[
                dict(
                    CONCERN,
                    id=1,
                    compare=-1,
                    term="within 2 days",
                    counterpart="within five days of receipt",
                )
            ]
        )

    with connect(index) as db:
        result = investigate(
            db,
            item,
            SimpleNamespace(ask=answer),
            SimpleNamespace(find=lambda _: []),
            None,
            {},
        )
        verify(db, result)
    assert [e["document"] for e in result["evidence"]] == ["doc"]
    assert result["analysis"]["conflicts"][0]["sourceId"] == "r"
    assert "regulatoryContext" not in result and rule not in encode(result["analysis"]["trace"])


def test_dense_only_chunk_keeps_operational_synonym_and_adjacent_terms(index):
    first = "The branch uses blue folders. "
    last = "A post-trip refund is available to riders. An original receipt is necessary."
    text = first + last
    with connect(index) as db:
        db.execute("UPDATE pages SET text=? WHERE page=1", (text,))
        pool = candidates(
            db,
            [("doc", 1)],
            ["Are members eligible for reimbursement after travel?"],
            {},
            [("doc", 1, len(first), len(text))],
        )
        assert any(e["quote"] == last and e["start"] == len(first) for e in pool)
        long = "Blue folder content " * 176 + "invoice reconciliation"
        db.execute("UPDATE pages SET text=? WHERE page=1", (long,))
        spans = candidates(db, [("doc", 1)], ["invoice reconciliation"], {})
        assert "invoice reconciliation" in spans[0]["quote"]
        assert all(long[e["start"] : e["end"]] == e["quote"] for e in spans)


def test_one_indexed_chunk_keeps_its_late_condition_in_one_ranking_slot(index):
    text = "Staff record a shipment before unloading. " * 24 + "Except for sealed containers."
    with connect(index) as db:
        db.execute("UPDATE pages SET text=? WHERE page=1", (text,))
        rows = candidates(db, [("doc", 1)], ["freight"], {}, [("doc", 1, 0, len(text))])
        # A lexical sentence can precede the intact semantic hit.
        assert [r["quote"] for r in rows].count(text) == 1


def test_dense_and_lexical_ranking_respects_full_policy_and_late_checks():
    locations = [("doc", i) for i in range(1, 11)] + [("other", 1)]
    assert _fused(locations, [(*loc, 0, 200) for loc in locations]) == locations
    pool = [dict(quote=str(i)) for i in range(64)]
    ranker = Mock()
    ranker.score.side_effect = lambda q, rows: list(range(len(rows)))
    rows = _rerank(pool, [{"text": "check A"}, {"text": "check B"}], ranker)
    assert rows[0]["quote"] == "63"
    assert [call.args[0] for call in ranker.score.call_args_list] == [
        "check A",
        "check B",
    ]


def test_expanded_order_scores_searches_independently_and_preserves_source_text():
    checks = [dict(text="late " * 350), dict(text="second action")]
    pool = [
        dict(code="A", title="Returns", quote="First"),
        dict(code="B", title="Sales", quote="Last"),
    ]
    ranker = Mock()
    ranker.score.return_value = [0, 1]
    ordered = _rerank(pool, checks, ranker, generated=["exception", "alias", "alias"])
    assert ordered == [pool[1], pool[0]]
    calls = ranker.score.call_args_list
    assert [c.args[0] for c in calls[1:4]] == ["second action", "exception", "alias"]
    assert all(c.args[1] == ["A Returns\nFirst", "B Sales\nLast"] for c in calls)
    assert len(calls) == 5


def test_trace_tracks_all_lanes_and_rejections_without_raw_queries_or_clues(index):
    clue = "Private regulatory context"
    checks = [{"id": f"q{i}", "text": f"booking notice condition {i}"} for i in range(16)]
    item = dict(ITEM, regulatoryContext=[clue], checks=checks)

    def answer(task, instructions, payload, schema, **_):
        assert len(payload["checks"]) == 16
        if task == "expand":
            assert payload["regulatoryContext"] == [clue]
            return dict(
                alternative="restricted alternate wording",
                competing="branch dispatch suspension",
            )
        if task == "contrast":
            assert len(payload["passages"]) == 1 and "regulatoryContext" not in payload
            return dict(concerns=[])
        assert task == "select" and "regulatoryContext" not in payload
        return dict(passages=[dict(id=1, checks=[16]), dict(id=999, checks=[3])], concerns=[])

    loc = ("doc", 1, 0, len(POOL[0]["quote"]))
    with connect(index) as db:
        result = investigate(
            db,
            item,
            SimpleNamespace(ask=answer),
            SimpleNamespace(find=lambda _: [loc]),
            None,
            {},
        )
        verify(db, result)
    assert "regulatoryContext" not in result
    trace = result["analysis"]["trace"]
    assert trace["version"] == 2 and len(trace["channels"]) == 19
    assert trace["channels"][0]["dense"] == [loc]
    assert trace["rejected"] == ["passage_id"] and len(trace["unlinkedChecks"]) == 15
    assert trace["selected"] == [trace["presented"][0]]
    assert set(trace["presented"]) <= set(trace["candidates"])
    assert all(
        value not in encode(trace)
        for value in (clue, QUESTION, "restricted alternate wording", POOL[0]["quote"])
    )


def test_selection_outage_withholds_unreviewed_matches_and_preserves_publication_order(
    index,
):
    ai = SimpleNamespace(ask=Mock(side_effect=RuntimeError("private provider details")))
    tasks = (("forms", dict(ITEM, number=i)) for i in range(1, 13))
    rows = list(investigate_all(index, tasks, ai, SimpleNamespace(find=lambda text: []), None, {}))
    assert [r["number"] for _, r in rows] == list(range(1, 13))
    with connect(index) as db:
        for kind, result in rows:
            verify(db, result)
            assert kind == "forms" and not result["evidence"] and "decision" not in result
            assert result["analysis"]["status"] == "unavailable"
            assert result["analysis"]["trace"]["fallback"] == [
                "expand",
                "select",
            ]
            assert not result["analysis"]["conflicts"] and "private" not in str(result)


@pytest.mark.parametrize(
    "response,status",
    [
        ({}, "unavailable"),
        ({"passages": []}, "partial"),
        ({"passages": [], "concerns": None}, "partial"),
        ({"passages": [{}], "concerns": [None]}, "partial"),
        ({"passages": [], "concerns": []}, "partial"),
    ],
)
def test_missing_expansion_and_malformed_analysis_do_not_abort_the_worker(index, response, status):
    ai = SimpleNamespace(ask=Mock(side_effect=[{}, response]))
    vectors = SimpleNamespace(find=lambda text: [])
    tasks = iter([("guides", ITEM)])
    [(kind, result)] = investigate_all(index, tasks, ai, vectors, None, {})
    assert kind == "guides" and result["analysis"]["status"] == status
    assert not result["analysis"]["followUp"] and not result["analysis"]["conflicts"]
    assert not result["evidence"]


def test_empty_valid_selection_is_not_an_outage_or_a_finding(index):
    expansion = dict(alternative="reservation notice", competing="suspends branch dispatch")
    ai = SimpleNamespace(ask=Mock(side_effect=[expansion, dict(passages=[], concerns=[])]))
    with connect(index) as db:
        result = investigate(db, ITEM, ai, SimpleNamespace(find=lambda text: []), None, {})
    assert result["analysis"]["status"] == "complete" and result["analysis"]["followUp"]
    assert not result["evidence"] and not result["analysis"]["conflicts"]
    assert "decision" not in result and "finding" not in result


@pytest.mark.parametrize("outage", [True, False])
def test_independent_comparison_is_limited_to_shortlist_and_cannot_erase_it(index, outage):
    def answer(task, instructions, payload, schema, **kwargs):
        if task == "expand":
            return dict(alternative="reservation notice", competing="suspends branch dispatch")
        if task == "select":
            ids = {row[2]: row[0] for row in payload["passages"]}
            return dict(passages=[dict(id=ids[n], checks=[1]) for n in (1, 3)], concerns=[])
        assert task == "contrast"
        assert [e[2] for e in payload["passages"]] == [1, 3]
        if outage:
            raise RuntimeError("unavailable")
        return dict(
            concerns=[
                dict(
                    id=2,
                    compare=1,
                    kind="exception",
                    term="storm closure suspends branch dispatch",
                    counterpart="send booking notices",
                )
            ]
        )

    with connect(index) as db:
        result = investigate(
            db,
            ITEM,
            SimpleNamespace(ask=answer),
            SimpleNamespace(find=lambda text: []),
            None,
            {},
        )
        verify(db, result)
    assert [e["page"] for e in result["evidence"]] == [1, 3]
    assert (result["analysis"]["status"] == "partial") == outage
    assert bool(result["analysis"]["conflicts"]) != outage

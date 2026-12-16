"""Exercise the hosted SDK path with synthetic policies and no external network."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from readily import agent_review as agent
from readily.assisted import investigate
from readily.openai_review import ASTRA, OpenAIReview
from readily.project_index import chunks
from readily.project_store import SCHEMA, connect
from readily.project_worker import verify
from readily.request_cache import CachedReview
from readily.sources import encode
from readily.vertex import Allowance

Q = "Do staff notify borrowers within two days?"
PAGE = "Staff notify borrowers within two days."
OTHER = "For offshore deliveries, staff notify borrowers within five days."
ITEM = dict(question=Q, checks=[dict(id="first", text=Q)])


@pytest.fixture
def index(tmp_path):
    with connect(tmp_path, create=True) as db:
        db.executescript(SCHEMA)
        for doc, text, eligible in [
            ("main", PAGE, True),
            ("outside", OTHER, True),
            ("private", OTHER, False),
        ]:
            meta = dict(
                document=doc,
                role="policy",
                code=doc,
                title="Loans",
                total_pages=1,
                revised=None,
                eligible=eligible,
            )
            db.execute(
                "INSERT INTO files VALUES(?,?,?,?,?,?)",
                (doc, "policy", doc, doc, 0, encode(meta)),
            )
            db.execute("INSERT INTO pages VALUES(?,?,?)", (doc, 1, text))
            if eligible:
                list(chunks(db, meta, [text]))
        yield db


def start(db, item=ITEM):
    return agent.Investigation(db, item, [agent.materialize(db, f"main.1.0.{len(PAGE)}")])


def link(n, *, first=1, last=1, direct=(1,), context=(), qualification=()):
    by_role = dict(direct=direct, context=context, qualification=qualification)
    links = [dict(check=i, relation=r) for r, ids in by_role.items() for i in ids]
    return dict(id=n, first=first, last=last, links=links)


def decision():
    return dict(
        passages=[link(2, direct=[], qualification=[1]), link(1)],
        unlinked=[],
        concerns=[
            dict(
                id=2,
                compare=1,
                term="within five days",
                counterpart="within two days",
                kind="exception",
            )
        ],
    )


def test_reuse_rebinds_citations_and_flags_without_saving_search_text(index):
    def complete(case):
        reply = json.loads(
            case.call("search", encode(dict(phrase="offshore deliveries", within=0)))
        )
        assert reply["passages"][0][0] == 2
        return case.answer(decision())

    client = SimpleNamespace(
        map=None,
        vector=None,
        budget=Allowance(1),
        sdk_review=True,
        investigate=Mock(side_effect=complete),
    )
    cached = CachedReview(client)
    for name in ("first", "second"):
        item = dict(ITEM, checks=[dict(id=name, text=Q)])
        session = start(index, item)
        trace = dict(pages=[], rejected=[])
        rows, flags = session.finish(cached.investigate(session), trace)
        verify(index, dict(item, evidence=rows))
        assert all(e["checks"] == [name] for e in rows)
        assert flags[0]["evidence"] == [rows[0]["id"]]
        assert flags[0]["compare"] == rows[1]["id"]
        assert "offshore" not in encode(trace)
    assert client.investigate.call_count == 1
    assert cached.stats()["responseCacheHits"] == {"investigate": 1}


def test_unknown_coordinates_cannot_enter_agent_evidence(index):
    with pytest.raises(ValueError):
        agent.materialize(index, f"private.1.0.{len(OTHER)}")
    session = start(index)
    for remaining in (agent.MAX_CALLS - 1, 0):
        r = json.loads(session.call("read_context", encode({"passage_id": 99})))
        assert "1 to 1" in r["error"] and r["remaining"] == remaining
        assert ("Correct" if remaining else "Finish") in r["action"]
    assert "limit" in session.call("search", encode(dict(phrase="offshore", within=0)))
    assert len(session.steps) == 2
    response = session.answer(decision())
    assert not response["valid"]
    trace = dict(pages=[], rejected=[])
    rows, flags = session.finish(response, trace)
    assert [e["document"] for e in rows] == ["main"] and not flags
    assert trace["rejected"] == ["passage_id", "concern_id"]


def test_last_tool_gets_one_correction_and_empty_search_is_an_observation(index, monkeypatch):
    monkeypatch.setattr(agent, "MAX_CALLS", 1)
    session = start(index)
    failure = json.loads(session.call("search", encode(dict(phrase="x", within=0))))
    assert failure["remaining"] == 1 and "phrase" in failure["error"]
    reply = json.loads(session.call("search", encode(dict(phrase="offshore", within=0))))
    assert reply["remaining"] == 0 and reply["passages"]
    assert session.steps[-1]["retry"] and session.answer(decision())["valid"]
    empty = start(index)
    observation = json.loads(empty.call("search", encode(dict(phrase="unmatched", within=0))))
    assert not observation["passages"] and "No new matches" in observation["note"]
    assert "invalid" not in empty.steps[0]


def test_previews_are_navigation_only_until_read(index):
    text = PAGE + " " + OTHER
    index.execute("UPDATE pages SET text=? WHERE doc='main'", (text,))
    session = start(index)
    preview, units = json.loads(session.payload)["passages"][0][-2:]
    assert preview["after"] == OTHER[:64] and units == [[1, PAGE]]
    assert agent.resolve(
        ITEM, session.pool, dict(passages=[link(1, last=2)], unlinked=[], concerns=[])
    )[2]
    reply = json.loads(session.call("read_context", encode(dict(passage_id=1))))
    assert reply["passages"][0][-1] == [[1, OTHER]]


@pytest.mark.parametrize("outage", [True, False])
def test_hosted_investigation_preserves_initial_expansion_and_degrades_safely(index, outage):
    class Client:
        sdk_review = True
        model_for = staticmethod(OpenAIReview.model_for)

        def ask(self, task, *args, **kwargs):
            assert task == "expand"
            return dict(alternative="borrower notification", competing="mail delays")

        def investigate(self, case):
            assert 1 <= len(case.pool) <= 32
            if outage:
                raise RuntimeError("private provider error")
            return case.answer(dict(passages=[link(1)], unlinked=[], concerns=[]))

    result = investigate(index, ITEM, Client(), SimpleNamespace(find=lambda text: []), None, {})
    verify(index, result)
    trace = result["analysis"]["trace"]
    assert trace["runtime"] == "agents_sdk" and trace["models"]["investigate"] == ASTRA
    assert trace["channels"][0]["kind"] == "original"
    assert "private provider error" not in encode(result)
    if outage:
        assert trace["fallback"] == ["investigate", "wording_only"]
        assert result["analysis"]["status"] == "unavailable"
    else:
        assert result["analysis"]["status"] == "complete"
        assert result["analysis"]["relations"] == "v1"
        assert len(result["evidence"]) == 1 and not trace["agentTools"]


def test_focus_and_link_roles_are_local_to_one_check_and_one_quote(index):
    from readily.curation import curate
    from readily.project_worker import InputError

    text = "Office hours vary.\n" + PAGE + " Some locations close early."
    index.execute("UPDATE pages SET text=? WHERE doc='main'", (text,))
    row = agent.materialize(index, f"main.1.0.{len(text)}")
    checks = [dict(id=key, text=key) for key in ("notice", "method", "fee", "timing")]
    item = dict(question=Q, checks=checks, analysis=dict(relations="v1"))
    case = agent.Investigation(index, item, [row])
    assert json.loads(case.payload)["passages"][0][-1][1] == [2, PAGE]
    response = dict(
        passages=[link(1, first=2, last=2, context=[2], qualification=[4])],
        unlinked=[3],
        concerns=[],
    )
    rows, flags, errors = agent.resolve(item, [row], response)
    assert not flags and not errors
    focused = rows[0]
    assert focused["start"] == text.index(PAGE) and focused["quote"] == PAGE
    assert focused["directChecks"] == ["notice"]
    assert focused["qualificationChecks"] == ["timing"]
    assert focused["checks"] == ["notice", "method", "timing"]
    verify(index, dict(item, evidence=rows))
    more = dict(row, checks=[c["id"] for c in checks], directChecks=[], qualificationChecks=[])
    assert curate(dict(item, evidence=[focused, more]))["curation"]["primary"] == [
        focused["id"],
        row["id"],
    ]
    with pytest.raises(InputError):
        verify(index, dict(item, evidence=[dict(focused, directChecks=["fee"])]))


@pytest.mark.parametrize(
    "updates",
    [
        dict(first=0),
        dict(last=2),
        dict(first=2, last=1),
        dict(direct=[2]),
        dict(direct=[]),
        dict(qualification=[1]),
        dict(context=[1]),
    ],
)
def test_invalid_or_ambiguous_links_never_become_direct_evidence(index, updates):
    session = start(index)
    output = dict(passages=[link(1, **updates)], concerns=[], unlinked=[])
    rows, flags, errors = agent.resolve(ITEM, session.pool, output)
    assert not rows and not flags and errors
    assert not session.answer(output)["valid"]


def test_a_check_can_have_no_match_but_cannot_silently_disappear(index):
    session = start(index)
    output = dict(passages=[], concerns=[], unlinked=[1])
    assert session.answer(output)["valid"]
    assert not session.answer(dict(output, unlinked=[]))["valid"]


def test_invalid_sibling_links_cannot_discard_an_independent_valid_link(index):
    item = dict(ITEM, checks=ITEM["checks"] + [dict(id="second", text="Other terms")])
    session = start(index, item)
    output = dict(passages=[link(1, direct=[1, 2, 77], context=[2])], concerns=[], unlinked=[])
    rows, _, errors = agent.resolve(item, session.pool, output)
    assert errors == ["check_id", "ambiguous_relation", "check_accounting"]
    assert rows[0]["directChecks"] == rows[0]["checks"] == ["first"]
    contradictory = dict(passages=[link(1, direct=[1, 2])], concerns=[], unlinked=[2])
    rows, _, errors = agent.resolve(item, session.pool, contradictory)
    assert errors == ["check_id"] and rows[0]["checks"] == ["first"]


@pytest.mark.parametrize("gap", [" \n", "", " except "])
def test_only_adjacent_fragments_can_rejoin_and_still_match_source(index, gap):
    left, right = "A storage unit (maximum", "four crates) at each stop."
    text = left + gap + right
    index.execute("UPDATE pages SET text=? WHERE doc='main'", (text,))
    first = agent.materialize(index, f"main.1.0.{len(left)}")
    second = agent.materialize(index, f"main.1.{len(left) + len(gap)}.{len(text)}")
    session = agent.Investigation(index, ITEM, [second, first])
    if gap.strip():
        assert session.pool == [second, first]
    else:
        assert [e["quote"] for e in session.pool] == [text]
        rows, _, errors = agent.resolve(
            ITEM, session.pool, dict(passages=[link(1)], unlinked=[], concerns=[])
        )
        assert not errors
        verify(index, dict(ITEM, evidence=rows))


@pytest.mark.parametrize("tool_limit", [1, 4])
def test_real_sdk_runner_performs_two_model_turns_against_fake_transport(
    index, monkeypatch, tool_limit
):
    monkeypatch.setattr(agent, "MAX_CALLS", tool_limit)
    sent = []

    def model(request):
        body = json.loads(request.content)
        sent.append(body)
        assert body["store"] is False and body["model"] == ASTRA
        expected = [] if len(sent) > tool_limit else ["read_context", "search"]
        assert sorted(t["name"] for t in body.get("tools", [])) == expected
        if len(sent) == 1:
            item = dict(
                id="fc_1",
                type="function_call",
                call_id="call_1",
                name="search",
                arguments=encode(dict(phrase="offshore deliveries", within=0)),
                status="completed",
            )
        else:
            assert "within five days" in encode(body["input"])
            item = dict(
                id="msg_1",
                type="message",
                role="assistant",
                status="completed",
                content=[dict(type="output_text", annotations=[], text=encode(decision()))],
            )
        return httpx.Response(
            200,
            json=dict(
                id="resp_test",
                object="response",
                created_at=1,
                model=ASTRA,
                status="completed",
                tools=[],
                output=[item],
                tool_choice="auto",
                parallel_tool_calls=True,
                usage=dict(
                    input_tokens=200,
                    output_tokens=60,
                    total_tokens=260,
                    input_tokens_details=dict(cached_tokens=40, cache_write_tokens=10),
                    output_tokens_details=dict(reasoning_tokens=0),
                ),
            ),
        )

    session = start(index)
    budget = Allowance(2)
    output = asyncio.run(agent._run(session, "test", budget, transport=httpx.MockTransport(model)))
    assert len(sent) == 2 and budget.stats()["calls"] == {"investigate": 2}
    assert budget.reserved == 0 and output["valid"]
    rows, flags = session.finish(output, dict(pages=[], rejected=[]))
    assert len(flags) == 1 and len(rows) == 2
    verify(index, dict(ITEM, evidence=rows))


@pytest.mark.parametrize("repair", [True, False])
def test_sdk_repair_is_one_grounded_turn_without_more_tools(index, repair):
    sent = []

    def model(req):
        body = json.loads(req.content)
        sent.append(body)
        if len(sent) == 2:
            assert not body.get("tools")
            assert "passage_id" in encode(body["input"])
            assert PAGE in encode(body["input"])
        n = 1 if repair and len(sent) == 2 else 91
        output = dict(passages=[link(n)], concerns=[], unlinked=[])
        item = dict(
            id="msg_test",
            type="message",
            role="assistant",
            status="completed",
            content=[dict(type="output_text", text=encode(output), annotations=[])],
        )
        return httpx.Response(
            200,
            json=dict(
                id="resp_test",
                object="response",
                created_at=1,
                model=ASTRA,
                status="completed",
                tools=[],
                output=[item],
                tool_choice="auto",
                parallel_tool_calls=False,
                usage=dict(input_tokens=150, output_tokens=80, total_tokens=230),
            ),
        )

    case = start(index)
    result = asyncio.run(
        agent._run(case, "test", Allowance(2), transport=httpx.MockTransport(model))
    )
    assert len(sent) == 2
    assert result["repair"]["recovered"] is repair
    assert "passage_id" in result["repair"]["errors"]
    rows, _ = case.finish(result, dict(pages=[], rejected=[]))
    assert [r["quote"] for r in rows] == ([PAGE] if repair else [])

"""No external calls. Audit the actual Responses wire format and shared allowance."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, call

import httpx
import pytest

from readily import openai_review as api
from readily import vertex
from readily.assisted import SELECTION

COUNT = {"input_tokens": 150}
ANSWER = {"passages": [{"id": 1, "checks": [2]}]}


def success(answer=ANSWER, **changes):
    message = {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}
    return {
        "status": "completed",
        "model": api.ASTRA,
        "output": [{"type": "reasoning"}, message],
        "usage": {"input_tokens": 150, "output_tokens": 23},
        **changes,
    }


@pytest.fixture
def offline(monkeypatch):
    sent, replies = [], []

    def handler(request):
        sent.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply()
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    monkeypatch.setattr(vertex.time, "sleep", lambda _: None)
    embedded = httpx.Client(
        transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected Vertex call"))
    )
    embeddings = vertex.VertexReview("test", 5, token=lambda: "unused", client=embedded)
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    review = api.OpenAIReview(embeddings, "private-key", client=client)
    yield review, sent, replies
    review.close()
    assert client.is_closed and embedded.is_closed


def ask(model, task="select", text="private data"):
    return model.ask(task, "Select.", {"input": text}, SELECTION, max_output=300)


@pytest.mark.parametrize(
    "task,model,effort,rates",
    [
        ("select", "gpt-6.3-astra", "medium", (8, 40)),
        ("extract-guide", "gpt-6.3-astra", "medium", (8, 40)),
        ("expand", "gpt-6.2-sol", "low", (2, 10)),
    ],
)
def test_routes_strict_schema_and_charges_actual_usage(offline, task, model, effort, rates):
    review, sent, replies = offline
    replies.extend([COUNT, success(model=model)])
    assert ask(review, task) == ANSWER
    assert review.budget is review._vertex.budget
    assert review.vector == review._vertex.vector and review.map == review._vertex.map
    count, generate = sent
    assert [str(r.url) for r in sent] == [api.URL + "/input_tokens", api.URL]
    assert all(r.headers["Authorization"] == "Bearer private-key" for r in sent)
    counting, body = (json.loads(r.content) for r in sent)
    assert all(body[k] == v for k, v in counting.items())
    assert body["model"] == review.model_for(task) == model
    assert body["reasoning"] == {"effort": effort} and body["store"] is False
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert "prompt_cache_breakpoint" not in generate.content.decode()
    assert "prompt_cache_options" not in counting
    assert "private data" in body["input"] and "private data" not in body["instructions"]
    assert body["max_output_tokens"] > 300
    fmt = body["text"]["format"]
    assert fmt["strict"] and fmt["type"] == "json_schema"
    schema = fmt["schema"]
    for obj in [schema, schema["properties"]["passages"]["items"]]:
        assert obj["additionalProperties"] is False and set(obj["required"]) == set(
            obj["properties"]
        )
    assert "additionalProperties" not in SELECTION
    assert review.budget.spent == rates[0] * 150 + rates[1] * 23 and review.budget.reserved == 0
    assert review.budget.stats()["cachedInputTokens"] == {task: 0}
    assert review.budget.stats()["cacheWriteTokens"] == {task: 0}


@pytest.mark.parametrize(
    "task,model,expected,hold,settled",
    [("select", api.ASTRA, 1622.4, 95430, 1623), ("expand", api.SOL, 405.6, 11058, 406)],
)
def test_cached_reads_and_writes_are_distinct_subsets_of_input(
    offline, task, model, expected, hold, settled
):
    review, _, replies = offline
    meter = Mock()
    review.budget = vertex.Allowance(1, meter=meter)
    usage = dict(
        input_tokens=150,
        output_tokens=23,
        input_tokens_details={"cached_tokens": 71, "cache_write_tokens": 21},
    )
    replies.extend([{"input_tokens": 151}, success(model=model, usage=usage)])
    assert ask(review, task) == ANSWER
    meter.hold.assert_called_once_with(hold)
    meter.settle.assert_called_once_with(meter.hold.return_value, settled)
    stats = review.budget.stats()
    assert stats["inputTokens"] == {task: 150}
    assert stats["cachedInputTokens"] == {task: 71}
    assert stats["cacheWriteTokens"] == {task: 21}
    assert stats["estimatedUSDByStage"] == {task: pytest.approx(expected / 1e6)}
    assert review.budget.spent == expected and review.budget.reserved == 0


@pytest.mark.parametrize(
    "details",
    [
        [],
        {"cached_tokens": True},
        {"cache_write_tokens": -1},
        {"cached_tokens": 100, "cache_write_tokens": 51},
    ],
)
def test_invalid_cache_usage_charges_full_hold_without_replay(offline, details):
    model, sent, replies = offline
    usage = dict(input_tokens=150, output_tokens=23, input_tokens_details=details)
    replies.extend([COUNT, success(usage=usage)])
    with pytest.raises(RuntimeError):
        ask(model)
    assert len(sent) == 2 and model.budget.spent == 150 * 10 + 2348 * 40
    stats = model.budget.stats()
    assert not stats["cachedInputTokens"] and not stats["cacheWriteTokens"]
    assert stats["estimatedUSDByStage"]["select"] == stats["estimatedUSD"]


def test_external_budget_denial_prevents_generation(offline):
    model, sent, replies = offline
    meter = Mock()
    meter.hold.side_effect = RuntimeError("budget")
    model.budget = vertex.Allowance(1, meter=meter)
    replies.append(COUNT)
    with pytest.raises(RuntimeError, match="budget"):
        ask(model)
    assert len(sent) == 1 and model.budget.reserved == model.budget.spent == 0
    meter.settle.assert_not_called()


@pytest.mark.parametrize("count", [None, 0, False, 150.2, 40_001])
def test_count_is_mandatory_before_generation(offline, count):
    model, sent, replies = offline
    replies.append({"input_tokens": count})
    with pytest.raises(RuntimeError):
        ask(model)
    assert len(sent) == 1 and model.budget.spent == model.budget.reserved == 0


def test_rejects_unsafe_input_before_count(offline):
    model, sent, _ = offline
    for text in ["https://sample.invalid/?token=private", "A" * 130001]:
        with pytest.raises(ValueError):
            ask(model, text=text)
    assert not sent


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("private-key"),
        httpx.WriteTimeout("private data"),
        httpx.WriteError("private data"),
        httpx.Response(403, text="private data"),
        httpx.Response(408),
        httpx.Response(504),
        httpx.Response(307, headers={"Location": "https://other.invalid"}),
        httpx.Response(200, text="private data"),
        success(model=api.SOL),
        success(status="incomplete"),
        success(usage={"input_tokens": True, "output_tokens": 20}),
        success(usage={"input_tokens": 150, "output_tokens": 100000}),
        success(output=[{"type": "message", "content": [{"type": "refusal"}]}]),
        success({"passages": [{"id": True, "checks": []}]}),
        success({"passages": [], "extra": "private data"}),
    ],
)
def test_rejects_invalid_or_ambiguous_generation_without_replay_or_secret_leak(offline, failure):
    model, sent, replies = offline
    replies.extend([COUNT, failure])
    with pytest.raises(RuntimeError) as exc:
        ask(model)
    assert "private" not in str(exc.value)
    assert len(sent) == 2 and model.budget.spent > 0 and model.budget.reserved == 0
    assert model.budget.stats()["calls"]["failed"] == 1


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout("private"), httpx.Response(429)])
def test_count_and_generation_each_retry_once_and_only_charge_successful_generation(
    offline, failure
):
    model, sent, replies = offline
    replies.extend([httpx.Response(503), COUNT, failure, success()])
    assert ask(model) == ANSWER
    assert len(sent) == 4 and model.budget.spent == 8 * 150 + 40 * 23
    assert model.budget.stats()["calls"] == {"select": 2, "failed": 1}
    assert model.budget.reserved == 0


@pytest.mark.parametrize("status", [502, 503])
def test_expand_reserves_again_after_a_transient_error(offline, status):
    model, sent, replies = offline
    meter = Mock()
    meter.hold.side_effect = ["first", "second"]
    model.budget = vertex.Allowance(1, meter=meter)
    replies.extend([COUNT, httpx.Response(status, text="private data"), success(model=api.SOL)])
    assert ask(model, "expand") == ANSWER
    count, first, retry = sent
    assert str(count.url) == api.URL + "/input_tokens"
    assert first.content == retry.content and json.loads(retry.content)["store"] is False
    assert meter.mock_calls == [
        call.hold(11055),
        call.settle("first", 11055),
        call.hold(11055),
        call.settle("second", 530),
    ]
    stats = model.budget.stats()
    assert stats["failedAttempts"] == {f"expand_http_{status}": 1}
    assert "private" not in json.dumps(stats) and model.budget.reserved == 0


def test_failed_generation_can_consume_the_budget_for_its_retry(offline):
    model, sent, replies = offline
    model.budget.limit = 20_000
    replies.extend([COUNT, httpx.Response(503), success(model=api.SOL)])
    with pytest.raises(RuntimeError, match="budget"):
        ask(model, "expand")
    assert len(sent) == 2 and model.budget.capped
    assert model.budget.spent == 11055 and model.budget.reserved == 0


def test_mixed_transient_failures_share_one_retry(offline):
    model, sent, replies = offline
    replies.extend(
        [COUNT, httpx.ConnectError("private"), httpx.Response(503, text="private"), success()]
    )
    with pytest.raises(RuntimeError, match="503") as exc:
        ask(model)
    assert "private" not in str(exc.value) and len(sent) == 3
    assert model.budget.stats()["failedAttempts"] == {"select_transport": 1, "select_http_503": 1}
    assert model.budget.reserved == 0


def test_preflight_avoids_unaffordable_calls_without_disabling_cheaper_tasks(offline):
    model, sent, replies = offline
    model.budget.limit = 20_000
    with pytest.raises(RuntimeError, match="budget"):
        ask(model)
    assert not sent and model.budget.capped
    replies.extend([COUNT, success(model=api.SOL)])
    assert ask(model, "expand") == ANSWER


@pytest.mark.parametrize("enough", [True, False])
def test_inflight_generation_settles_before_a_contending_call_can_spend(
    offline, monkeypatch, enough
):
    model, sent, replies = offline
    started, release, waiting = Event(), Event(), Event()
    funds = model.budget._funds
    wait = funds.wait

    def observe(timeout):
        assert 0 < timeout <= 5
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(funds, "wait", observe)

    def generate():
        started.set()
        assert release.wait(5)
        return httpx.Response(200, json=success())

    replies.extend([COUNT, generate, COUNT, success()])
    cost = 150 * 8 + 23 * 40
    with ThreadPoolExecutor(2) as pool:
        result = pool.submit(ask, model)
        try:
            assert started.wait(5)
            model.budget.limit = model.budget.reserved + (cost if enough else 0)
            second = pool.submit(ask, model)
            assert waiting.wait(3)
            assert len(sent) == 3 and not model.budget.capped
        finally:
            release.set()
        assert result.result() == ANSWER
        if enough:
            assert second.result() == ANSWER
        else:
            with pytest.raises(RuntimeError, match="budget"):
                second.result()
    assert len(sent) == (4 if enough else 3)
    assert model.budget.reserved == 0 and model.budget.capped != enough
    assert model.budget.spent == (2 if enough else 1) * cost

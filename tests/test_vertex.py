"""Vertex protocol and spending limits, using only injected tokens and in-process HTTP."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import numpy as np
import pytest

from readily import vertex


@pytest.fixture
def provider(monkeypatch):
    requests, responses = [], []

    def respond(request):
        requests.append(request)
        return responses.pop(0)

    monkeypatch.setattr(vertex.time, "sleep", lambda _: None)
    client = httpx.Client(transport=httpx.MockTransport(respond))
    model = vertex.VertexReview("isolated", 1, token=lambda: "test-token", client=client)
    yield model, requests, responses
    model.close()


def completion(text='{"ok":true}', status="STOP"):
    parts = [{"thought": True, "text": "ignored"}, {"text": text}]
    return httpx.Response(
        200,
        json={
            "usageMetadata": dict(
                promptTokenCount=100, candidatesTokenCount=5, thoughtsTokenCount=4
            ),
            "candidates": [dict(finishReason=status, content={"parts": parts})],
        },
    )


def ask(model, payload=None):
    return model.ask(
        "review", "Select text.", payload or {"input": "Sample"}, {"type": "object"}, max_output=300
    )


def test_structured_request_separates_instructions_and_prices_output_including_thoughts(provider):
    model, requests, responses = provider
    responses.append(completion())
    assert ask(model) == {"ok": True}
    (request,) = requests
    assert request.headers["Authorization"] == "Bearer test-token"
    assert request.url.host == vertex.HOST and "/locations/us/" in request.url.path
    body = json.loads(request.content)
    assert "Sample" not in str(body["systemInstruction"])
    assert body["generationConfig"]["responseJsonSchema"] == {"type": "object"}
    assert body["generationConfig"]["maxOutputTokens"] == 300
    assert model.budget.spent == pytest.approx(100 * vertex.INPUT + 9 * vertex.OUTPUT)
    assert model.budget.reserved == 0
    assert model.budget.stats()["inputTokens"] == {"review": 100}
    assert model.budget.stats()["outputTokens"] == {"review": 9}


def test_cached_prompt_and_thoughts_count_once_in_vertex_total(provider):
    model, _, responses = provider
    data = completion().json()
    data["usageMetadata"].update(cachedContentTokenCount=90, totalTokenCount=109)
    responses.append(httpx.Response(200, json=data))
    assert ask(model) == {"ok": True}
    stats = model.budget.stats()
    assert stats["inputTokens"] == {"review": 100}
    assert stats["cachedInputTokens"] == {"review": 90}
    assert stats["cacheWriteTokens"] == {"review": 0}
    assert stats["outputTokens"] == {"review": 9}
    assert stats["estimatedUSDByStage"] == {"review": 0.000020075}
    assert stats["estimatedUSD"] == 0.000020075
    json.dumps(stats)


def test_fractional_costs_settle_exactly_at_the_allowance_limit():
    budget = vertex.Allowance(0.000001)
    for _ in range(10):
        budget.hold("test", 0.1)
        budget.settle(0.1, 0.1, False, task="test")
    assert budget.spent == budget.limit == 1
    assert budget.reserved == 0
    with pytest.raises(RuntimeError, match="budget"):
        budget.hold("test", 0.01)


def test_external_meter_handles_overlapping_equal_holds_in_settlement_order():
    meter = Mock()
    meter.hold.side_effect = ["a", "b"]
    budget = vertex.Allowance(1, meter=meter)
    first = budget.hold("first", 11.3)
    second = budget.hold("second", 11.3)
    budget.settle(11.3, 0.01, False, reservation=second, task="second")
    budget.settle(11.3, 11.3, True, reservation=first, task="first")
    assert meter.mock_calls == [
        call.hold(12),
        call.hold(12),
        call.settle("b", 1),
        call.settle("a", 12),
    ]
    assert budget.spent == 11.31 and budget.reserved == 0


def test_meter_settlement_failure_keeps_the_entire_hold(provider):
    model, requests, responses = provider
    meter = Mock()
    meter.settle.side_effect = RuntimeError("meter unavailable")
    model.budget = vertex.Allowance(1, meter=meter)
    responses.append(completion())
    with pytest.raises(RuntimeError, match="meter"):
        ask(model)
    assert len(requests) == 1 and model.budget.reserved > 0
    meter.settle.assert_called_once_with(meter.hold.return_value, 43)


@pytest.mark.parametrize("timeout", [httpx.ReadTimeout, httpx.WriteTimeout])
def test_connection_failure_retries_but_ambiguous_timeout_does_not(provider, monkeypatch, timeout):
    model, _, _ = provider
    calls = [httpx.ConnectTimeout("private"), completion(), timeout("private")]

    def respond(*args, **kwargs):
        response = calls.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(model.client, "post", respond)
    assert ask(model) == {"ok": True}
    with pytest.raises(RuntimeError, match="unavailable"):
        ask(model)
    assert not calls and model.budget.stats()["failedAttempts"] == {"review_transport": 2}
    assert not model.budget.reserved


def test_gateway_timeout_is_not_replayed(provider):
    model, requests, responses = provider
    responses.extend([httpx.Response(504), completion()])
    with pytest.raises(RuntimeError, match="504"):
        ask(model)
    assert len(requests) == 1 and model.budget.reserved == 0
    assert model.budget.stats()["failedAttempts"] == {"review_http_504": 1}
    assert model.budget.spent > 0


def test_token_refresh_failure_releases_unspent_reservation(provider):
    model, requests, _ = provider
    model.token = Mock(side_effect=RuntimeError("Credential refresh failed"))
    with pytest.raises(RuntimeError, match="Credential"):
        ask(model)
    assert not requests
    assert model.budget.spent == model.budget.reserved == 0


@pytest.mark.parametrize("failure", [httpx.ConnectError("offline"), httpx.Response(429)])
def test_embedding_failure_before_inference_only_charges_the_successful_retry(
    provider, monkeypatch, failure
):
    model, _, _ = provider
    response = httpx.Response(
        200,
        json={"usageMetadata": {"promptTokenCount": 16}, "embedding": {"values": [1] * vertex.DIM}},
    )
    monkeypatch.setattr(model.client, "post", Mock(side_effect=[failure, response]))
    model.vector("Query")
    assert model.budget.spent == 16 * vertex.VECTOR
    assert model.budget.reserved == 0
    assert model.budget.stats()["calls"] == {"embedding": 2, "failed": 1}


@pytest.mark.parametrize(
    "header,delay",
    [("4", 4), ("Thu, 01 Jan 1970 00:00:04 GMT", 4), ("invalid", 1)],
)
def test_shared_retry_pause_observes_provider_and_later_extensions(
    provider, monkeypatch, header, delay
):
    model, requests, responses = provider
    responses.extend([httpx.Response(429, headers={"Retry-After": header}), completion()])
    sleeps = []

    def sleep(seconds):
        assert model.budget.reserved == 0
        if not sleeps:
            # Another generation task extends the pause while this one waits.
            model._defer(vertex.MODEL + ":generateContent", 0, "9")
        sleeps.append(seconds)

    clock = SimpleNamespace(time=lambda: 0, monotonic=lambda: sum(sleeps), sleep=sleep)
    monkeypatch.setattr(vertex, "time", clock)
    monkeypatch.setattr(vertex, "uniform", lambda *_: 0.25)
    assert ask(model) == {"ok": True}
    assert sleeps == [delay + 0.25, 9 - delay]
    assert len(requests) == 2


def test_excessive_retry_after_skips_all_generation_tasks_without_blocking_embeddings(provider):
    model, requests, responses = provider
    responses.append(httpx.Response(429, headers={"Retry-After": "3600"}))
    with pytest.raises(RuntimeError, match="wait budget"):
        ask(model)
    with pytest.raises(RuntimeError, match="wait budget"):
        model.ask("expand", "Suggest wording.", {}, {})
    assert model.budget.stats()["calls"] == {"review": 1, "failed": 1}
    assert not model.budget.reserved
    responses.append(
        httpx.Response(
            200,
            json={
                "usageMetadata": {"promptTokenCount": 1},
                "embedding": {"values": [1] * vertex.DIM},
            },
        )
    )
    assert model.vector("unaffected").shape == (vertex.DIM,)
    assert len(requests) == 2


def test_concurrent_identical_searches_share_only_one_embedding_per_job(provider, monkeypatch):
    model, _, _ = provider
    entered, finish = Event(), Event()
    calls = []

    def embed(text):
        calls.append(text)
        entered.set()
        assert finish.wait(5)
        return np.ones(vertex.DIM)

    monkeypatch.setattr(model, "_embed", embed)
    with ThreadPoolExecutor(4) as workers:
        futures = [workers.submit(model.vector, "shared wording") for _ in range(4)]
        assert entered.wait(5)
        finish.set()
        assert all(f.result() is futures[0].result() for f in futures)
    assert calls == ["shared wording"] and model.budget.stats()["vectorCacheHits"] == 3


def test_failed_inflight_embedding_releases_waiters_and_does_not_poison_cache(
    provider, monkeypatch
):
    model, _, _ = provider
    waiting = Event()
    calls = []

    class ObservedFuture(vertex.Future):
        def result(self, timeout=5):
            waiting.set()
            return super().result(timeout)

    def embed(text):
        calls.append(text)
        if len(calls) == 1:
            assert waiting.wait(5)
            raise ValueError("Invalid embedding")
        return np.ones(vertex.DIM)

    monkeypatch.setattr(vertex, "Future", ObservedFuture)
    monkeypatch.setattr(model, "_embed", embed)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(model.vector, "wording") for _ in range(2)]
        for future in futures:
            with pytest.raises(ValueError, match="Invalid embedding"):
                future.result(timeout=6)
    assert len(calls) == 1 and not model.cached
    assert model.budget.stats()["vectorCacheHits"] == 0
    result = model.vector("wording")
    assert len(calls) == 2 and model.vector("wording") is result
    assert not result.flags.writeable and model.budget.stats()["vectorCacheHits"] == 1


def test_reserved_funds_prevent_an_inflight_request_from_overspending(provider):
    model, requests, responses = provider
    budget = model.budget
    budget.hold("other", budget.limit)
    with pytest.raises(RuntimeError, match="budget"):
        ask(model)
    assert not budget.capped and not requests
    assert budget.stats()["calls"] == {"other": 1}
    budget.settle(budget.limit, 25, False)
    assert budget.spent == 25 and budget.reserved == 0


def test_transient_statuses_retry_once_and_bill_failed_attempts_conservatively(provider):
    model, requests, responses = provider
    responses.extend([httpx.Response(429), httpx.Response(503), completion()])
    with pytest.raises(RuntimeError, match="503"):
        ask(model)
    assert len(requests) == 2
    assert model.budget.stats()["calls"] == {"review": 2, "failed": 2}
    assert model.budget.spent > 0 and model.budget.reserved == pytest.approx(0)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"usageMetadata": {"promptTokenCount": -100}},
        {"usageMetadata": {"promptTokenCount": 100, "thoughtsTokenCount": -1}},
        {
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 2,
                "cachedContentTokenCount": True,
            }
        },
        {
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 2,
                "cachedContentTokenCount": 101,
            }
        },
        {"usageMetadata": {"promptTokenCount": 100, "totalTokenCount": 99}},
        {"usageMetadata": {"promptTokenCount": 100}},
    ],
)
def test_invalid_usage_accounts_for_the_reservation_instead_of_treating_the_call_as_free(
    provider, body
):
    model, requests, responses = provider
    responses.append(httpx.Response(200, json=body))
    with pytest.raises(RuntimeError):
        ask(model)
    assert len(requests) == 1 and model.budget.spent > 0
    assert model.budget.reserved == 0


@pytest.mark.parametrize(
    "text,status", [('{"ok":true}', "MAX_TOKENS"), ("bad json", "STOP"), ("[]", "STOP")]
)
def test_incomplete_or_invalid_generation_never_reaches_the_selector(provider, text, status):
    model, _, responses = provider
    responses.append(completion(text, status))
    with pytest.raises(ValueError, match="structured"):
        ask(model)
    assert model.budget.spent > 0 and model.budget.reserved == 0


def test_credentials_and_oversized_inputs_never_reach_transport(provider):
    model, requests, _ = provider
    for content in ("https://example.invalid/?token=secret", "x" * 130001):
        with pytest.raises(ValueError):
            ask(model, {"input": content})
        with pytest.raises(ValueError):
            model.vector(content)
    assert not requests and not model.budget.stats()["calls"]


def test_embeddings_validate_dimensions_and_cache_only_valid_normalized_vectors(provider):
    model, requests, responses = provider
    for values in ([1, 0], [0] * vertex.DIM, [3, 4] + [0] * (vertex.DIM - 2)):
        responses.append(
            httpx.Response(
                200,
                json={
                    "usageMetadata": {"promptTokenCount": 20},
                    "embedding": {"values": values},
                },
            )
        )
    for _ in range(2):
        with pytest.raises(ValueError, match="embedding"):
            model.vector("query")
    for _ in range(2):
        np.testing.assert_allclose(model.vector("query")[:2], [0.6, 0.8])
    assert len(requests) == 3 and model.budget.spent == pytest.approx(60 * vertex.VECTOR)
    assert all(json.loads(r.content)["outputDimensionality"] == vertex.DIM for r in requests)

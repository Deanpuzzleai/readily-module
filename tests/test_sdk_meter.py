"""No API credentials, SDK installation or provider traffic required."""

import asyncio
import json
from math import ceil
from unittest.mock import Mock

import httpx
import pytest

from readily import sdk_meter as meter
from readily.vertex import Allowance


def request(**override):
    body = dict(model=meter.ASTRA, input="Find sources", store=False, max_output_tokens=2600)
    return httpx.Request("POST", meter.URL, json={**body, **override})


def result(**override):
    details = {"cached_tokens": 71, "cache_write_tokens": 20}
    usage = dict(input_tokens=150, output_tokens=23, input_tokens_details=details)
    return dict(model=meter.ASTRA, status="completed", usage=usage) | override


@pytest.mark.parametrize("limit", [None, 2])
def test_real_httpx_hooks_meter_serial_turns_and_round_durable_spending_up(limit):
    external = Mock()
    balance = Allowance(limit, meter=external)
    m = meter.SDKMeter(balance)

    def handler(req):
        assert balance.reserved == (len(req.content) + 4096) * 10 + 2600 * 40
        assert str(req.url) == meter.URL
        return httpx.Response(200, json=result())

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            event_hooks={"request": [m.before], "response": [m.after]},
        ) as client:
            for _ in range(2):
                r = await client.send(request())
                assert r.json() == result() and balance.reserved == 0
        m.close()

    asyncio.run(run())
    stats = balance.stats()
    assert stats["limitUSD"] == limit
    assert stats["calls"] == {"investigate": 2}
    assert stats["cachedInputTokens"] == {"investigate": 142}
    assert stats["cacheWriteTokens"] == {"investigate": 40}
    charge = 59 * 8 + 71 * 0.40 + 20 * 10 + 23 * 40
    assert balance.spent == charge * 2
    assert stats["estimatedUSDByStage"] == {"investigate": pytest.approx(balance.spent / 1e6)}
    assert external.hold.call_count == external.settle.call_count == 2
    external.settle.assert_called_with(external.hold.return_value, ceil(charge))


@pytest.mark.parametrize(
    "params",
    [
        dict(model="unexpected"),
        dict(store=True),
        dict(max_output_tokens=2700),
        dict(stream=True),
        dict(prompt_cache_options={"ttl": "12h"}),
        dict(service_tier="priority"),
        dict(previous_response_id="other"),
        dict(input="X" * 80_000),
    ],
)
def test_block_changed_wire_contract_without_charges(params):
    m = meter.SDKMeter(Allowance(1))
    with pytest.raises(RuntimeError):
        asyncio.run(m.before(request(**params)))
    m.close()
    assert m.budget.spent == m.budget.reserved == 0


def test_no_count_or_generation_when_disallowed():
    m = meter.SDKMeter(Allowance(0.01))
    with pytest.raises(RuntimeError, match="budget"):
        asyncio.run(m.before(request()))
    with pytest.raises(RuntimeError):
        asyncio.run(
            m.before(httpx.Request("POST", "https://other.invalid", content=request().content))
        )
    assert not m.budget.counts and m.budget.capped


@pytest.mark.parametrize("tokens", [None, True, 0, 40_001, 40_000])
def test_large_turns_count_only_the_context_and_never_redirect(tokens):
    m = meter.SDKMeter(Allowance(1))
    req = request(input="X" * 37000, metadata={"id": "omit"}, instructions="test")
    req.headers.update({"Authorization": "Bearer test", "Cookie": "omit"})
    calls = []

    def handler(request):
        if str(request.url) == meter.URL:
            assert tokens == meter.INPUT_LIMIT and m.budget.reserved == 504_000
            return httpx.Response(200, json=result())
        calls.append(request)
        assert str(request.url) == meter.URL + "/input_tokens"
        assert request.headers["authorization"] == "Bearer test"
        assert request.extensions["timeout"] == httpx.Timeout(20).as_dict()
        assert "cookie" not in request.headers
        assert set(json.loads(request.content)) == {"input", "instructions", "model"}
        if tokens is None:
            return httpx.Response(307, headers={"Location": "https://other.invalid"})
        return httpx.Response(200, json={"input_tokens": tokens})

    async def run():
        async with meter.SDKClient(
            meter=m, transport=httpx.MockTransport(handler), follow_redirects=True
        ) as client:
            await client.send(req)

    if tokens == meter.INPUT_LIMIT:
        asyncio.run(run())
        assert m.budget.counts == {"investigate": 1}
    else:
        with pytest.raises(RuntimeError):
            asyncio.run(run())
        assert m.budget.spent == m.budget.reserved == 0
    assert len(calls) == 1


def test_preflight_and_generation_share_transport_without_sharing_cookies_or_defaults():
    m = meter.SDKMeter(Allowance(2))
    paths = []

    def handler(req):
        paths.append(req.url.path)
        assert "cookie" not in req.headers
        assert req.headers["authorization"] == "Bearer test"
        if req.url.path.endswith("/input_tokens"):
            assert "x-trace" not in req.headers and not m.budget.reserved
            payload = {"input_tokens": 13500}
        else:
            assert req.headers["x-trace"] == "example" and m.budget.reserved
            payload = result()
        return httpx.Response(200, json=payload, headers={"set-cookie": "session=omit; Path=/"})

    async def run():
        async with meter.SDKClient(
            meter=m, transport=httpx.MockTransport(handler), headers={"x-trace": "example"}
        ) as client:
            for _ in range(2):
                await client.post(
                    meter.URL,
                    headers={"authorization": "Bearer test"},
                    json=json.loads(request(input="x" * 37000).content),
                )
        assert client.is_closed

    asyncio.run(run())
    assert paths == ["/v1/responses/input_tokens", "/v1/responses"] * 2
    assert m.budget.counts == {"investigate": 2} and not m.budget.reserved


def test_count_near_limit_allows_affordable_work():
    m = meter.SDKMeter(Allowance(0.11))

    async def send(req, **kwargs):
        return httpx.Response(200, json={"input_tokens": 150})

    req = request()
    req.headers["Authorization"] = "Bearer test"
    asyncio.run(m.before(req, send=send))
    assert m.budget.reserved == 105_500
    with pytest.raises(RuntimeError, match="pending"):
        asyncio.run(m.before(request()))
    m.close()
    m.close()
    assert m.budget.reserved == 0 and m.budget.spent == 105_500
    assert m.budget.failures == {"investigate_transport": 1}


@pytest.mark.parametrize("code", [400, 429, 307, 500])
def test_known_rejections_cost_zero_unknown_outcomes_keep_reservation(code):
    m = meter.SDKMeter(Allowance(1))
    asyncio.run(m.before(request()))
    held = m.budget.reserved
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(m.after(httpx.Response(code, text="sensitive response")))
    m.close()
    assert "sensitive" not in str(exc.value)
    assert m.budget.spent == (0 if code in (400, 429) else held)
    assert m.budget.reserved == 0


@pytest.mark.parametrize(
    "bad",
    [
        {},
        result(model="wrong"),
        result(usage=None),
        result(usage={"input_tokens": 300, "output_tokens": 2601}),
        result(
            usage={
                "input_tokens": 300,
                "output_tokens": 1,
                "input_tokens_details": {"cached_tokens": 301},
            }
        ),
    ],
)
def test_invalid_readings_cannot_silently_release_budget(bad):
    m = meter.SDKMeter(Allowance(1))
    asyncio.run(m.before(request()))
    held = m.budget.reserved
    with pytest.raises(RuntimeError):
        asyncio.run(m.after(httpx.Response(200, json=bad)))
    m.close()
    assert m.budget.spent == held and m.budget.reserved == 0
    assert m.budget.failures == {"investigate_invalid_response": 1}


def test_incomplete_response_settles_measured_usage_but_blocks_tool_processing():
    m = meter.SDKMeter(Allowance(1))
    asyncio.run(m.before(request()))
    data = result(status="incomplete", usage={"input_tokens": 23, "output_tokens": 11})
    with pytest.raises(RuntimeError):
        asyncio.run(m.after(httpx.Response(200, json=data)))
    assert m.budget.spent == 23 * 10 + 11 * 40
    assert m.budget.failures == {"investigate_incomplete": 1}


@pytest.mark.parametrize("statuses", [(503, 200), (429, 429), (400,), (504,), (502, 503)])
def test_sdk_retries_one_transient_call_with_a_fresh_hold(monkeypatch, statuses):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(meter.asyncio, "sleep", AsyncMock())
    budget = Allowance(2)
    m = meter.SDKMeter(budget)
    calls = []

    def respond(req):
        assert budget.reserved > 0
        status = statuses[len(calls)]
        calls.append(req.content)
        return httpx.Response(status, json=result())

    async def run():
        async with meter.SDKClient(meter=m, transport=httpx.MockTransport(respond)) as client:
            await client.send(request())

    if statuses[-1] == 200:
        asyncio.run(run())
    else:
        with pytest.raises(RuntimeError):
            asyncio.run(run())
    assert len(calls) == budget.counts["investigate"] == len(statuses)
    assert len(set(calls)) == 1 and not budget.reserved
    assert budget.spent >= sum(
        (len(calls[0]) + 4096) * 10 + 2600 * 40 for s in statuses if s in (502, 503, 504)
    )

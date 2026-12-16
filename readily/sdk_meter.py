"""HTTPX hooks for one serial SDK investigation using the job's shared allowance."""

import asyncio
import json

import httpx

from .openai_review import ASTRA, CACHE_RATES, INPUT_LIMIT, RATES, URL, _usage
from .vertex import (
    CONNECTION_FAILURES,
    MAX_RETRIES,
    MAX_RETRY_WAIT,
    RETRYABLE_STATUS,
    retry_delay,
)

OUTPUT_LIMIT = 2600
_OUTPUT_COST = OUTPUT_LIMIT * RATES[ASTRA][1]
_WRITE_RATE = CACHE_RATES[ASTRA][1]
_TASK = "investigate"


async def _send(send, request, meter=None, **kwargs):
    """Retry one failed HTTP operation, never replay the agent or its earlier turns."""
    for attempt in range(MAX_RETRIES + 1):
        if meter:
            await meter.before(request, send=send)
        try:
            response = await send(request, **kwargs)
        except CONNECTION_FAILURES:
            if meter:
                meter._settle("connection", 0)
            if attempt == MAX_RETRIES:
                raise
            delay = 1
        else:
            status = response.status_code
            delay = retry_delay(response.headers.get("Retry-After"))
            if status not in RETRYABLE_STATUS or attempt == MAX_RETRIES or delay > MAX_RETRY_WAIT:
                if meter:
                    await meter.after(response)
                return response
            if meter:
                meter._settle(f"http_{status}", 0 if status == 429 else None)
            await response.aclose()
        await asyncio.sleep(delay)


class SDKClient(httpx.AsyncClient):
    """Use the investigation's own pool for both preflights and generations."""

    def __init__(self, *, meter, **kwargs):
        super().__init__(**kwargs)
        self.meter = meter

    async def send(self, request, **kwargs):
        request.headers.pop("cookie", None)
        kwargs["follow_redirects"] = False
        return await _send(super().send, request, self.meter, **kwargs)


async def _count(send, request, body):
    # Use the base HTTPX sender so the preflight cannot recursively invoke the
    # meter. A fresh request omits the SDK's cookies, defaults and tracing headers.
    fields = (
        "model",
        "instructions",
        "input",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "reasoning",
        "text",
    )
    count_request = httpx.Request(
        "POST",
        URL + "/input_tokens",
        headers={"Authorization": request.headers["Authorization"]},
        json={k: body[k] for k in fields if k in body},
        extensions={"timeout": httpx.Timeout(20).as_dict()},
    )
    response = await _send(send, count_request, auth=None, follow_redirects=False)
    if response.status_code != 200:
        raise ValueError
    return response.json()["input_tokens"]


class SDKMeter:
    """Reserve before each generation. Always call close() on timeout or cancellation."""

    def __init__(self, budget):
        self.budget = budget
        self._pending = None

    async def before(self, request, *, send=None):
        if self._pending is not None:
            raise RuntimeError("Previous AI call is still pending")
        try:
            if request.method != "POST" or str(request.url) != URL or len(request.content) > 80_000:
                raise ValueError
            body = json.loads(request.content)
            if (
                body["model"] != ASTRA
                or body["store"] is not False
                or body["max_output_tokens"] != OUTPUT_LIMIT
                or body.get("stream")
                or body.get("service_tier") not in (None, "default")
                or body.get("prompt_cache_options") is not None
                or body.get("prompt_cache_retention") is not None
                or any(
                    body.get(k) is not None
                    for k in ("previous_response_id", "conversation", "prompt")
                )
            ):
                raise ValueError
            # Self-contained text requests: reserve a token per byte plus framing.
            # Count explicitly for larger turns or when the estimate could stop
            # an otherwise affordable review near the end of the job.
            bound = len(request.content) + 4096
            if bound > INPUT_LIMIT or (
                self.budget.limit is not None
                and bound * _WRITE_RATE + _OUTPUT_COST > self.budget.limit - self.budget.spent
            ):
                self.budget.preflight(_WRITE_RATE + _OUTPUT_COST)
                if send is None:
                    raise ValueError
                bound = await _count(send, request, body)
                if type(bound) is not int or not 0 < bound <= INPUT_LIMIT:
                    raise ValueError
        except (httpx.HTTPError, ValueError, KeyError, TypeError, RecursionError):
            raise RuntimeError("AI request unavailable or over input limit") from None
        reserved = bound * _WRITE_RATE + _OUTPUT_COST
        reservation = self.budget.hold(_TASK, reserved, wait=5)
        self._pending = bound, reserved, reservation

    def _settle(self, error, actual=None, usage=None, cached=0, writes=0):
        _, reserved, reservation = self._pending
        self._pending = None
        self.budget.settle(
            reserved,
            reserved if actual is None else actual,
            bool(error),
            f"{_TASK}_{error}",
            task=_TASK,
            reservation=reservation,
            usage=usage,
            cached=cached,
            writes=writes,
        )

    async def after(self, response):
        if self._pending is None:
            raise RuntimeError("No AI request pending")
        status = response.status_code
        if status != 200:
            rejected = status in (400, 401, 403, 404, 422, 429)
            self._settle(f"http_{status}", 0 if rejected else None)
            raise RuntimeError(f"AI investigation unavailable (HTTP {status})")
        try:
            await response.aread()
            data = response.json()
            if data["model"] != ASTRA:
                raise ValueError
            usage = data["usage"]
            actual, count, output, cached, writes = _usage(
                ASTRA, usage, self._pending[0], OUTPUT_LIMIT
            )
            if "cache_write_tokens" not in usage.get("input_tokens_details", {}):
                # Default multi-turn caching can incur writes. If this split is
                # missing, price unread inputs conservatively without inventing hits.
                actual += (count - cached) * (_WRITE_RATE - RATES[ASTRA][0])
        except (httpx.HTTPError, ValueError, KeyError, TypeError, RecursionError):
            self._settle("invalid_response")
            raise RuntimeError("AI investigation usage unavailable") from None
        failed = data.get("status") != "completed"
        self._settle(
            "incomplete" if failed else "",
            actual,
            (_TASK, count, output),
            cached,
            writes,
        )
        if failed:
            raise RuntimeError("AI investigation interrupted")

    def close(self):
        if self._pending is not None:
            self._settle("transport")

"""Job-scoped Responses adapter with Google embeddings and passage ranking."""

import json
import os
from decimal import Decimal

import httpx

from .privacy import require_safe_text
from .sources import encode
from .vertex import CONNECTION_FAILURES, MAX_RETRIES, RETRYABLE_STATUS, SYSTEM

ASTRA = "gpt-6.3-astra"
SOL = "gpt-6.2-sol"
RATES = {ASTRA: (8, 40), SOL: (2, 10)}  # USD per million input and output tokens
CACHE_RATES = {
    ASTRA: (Decimal("0.40"), 10),
    SOL: (Decimal("0.10"), Decimal("2.50")),
}  # read, 30m write
URL = "https://api.openai.com/v1/responses"
INPUT_LIMIT = 40_000
MAX_REVIEW_WORKERS = 12


def _strict(schema):
    """Copy the worker's small schema subset without changing the other provider's input."""
    node = dict(schema)
    if node["type"] == "object":
        props = {k: _strict(v) for k, v in node.get("properties", {}).items()}
        node.update(properties=props, required=list(props), additionalProperties=False)
    elif node["type"] == "array":
        node["items"] = _strict(node["items"])
    return node


def _matches(value, schema):
    kind = schema["type"]
    if kind == "object":
        props = schema["properties"]
        return (
            isinstance(value, dict)
            and value.keys() == props.keys()
            and all(_matches(value[k], sub) for k, sub in props.items())
        )
    if kind == "array":
        return isinstance(value, list) and all(_matches(v, schema["items"]) for v in value)
    return type(value) is {"integer": int, "string": str, "boolean": bool}.get(kind) and (
        "enum" not in schema or value in schema["enum"]
    )


def _answer(data, schema):
    if data["status"] != "completed":
        raise ValueError
    (message,) = [item for item in data["output"] if item["type"] == "message"]
    (part,) = message["content"]
    if part["type"] != "output_text" or not isinstance(part["text"], str):
        raise ValueError
    result = json.loads(part["text"])
    if not _matches(result, schema):
        raise ValueError
    return result


def _usage(model, usage, count, maximum):
    # A call without breakpoints is uncached if the provider omits the optional breakdown.
    inputs, outputs = usage["input_tokens"], usage["output_tokens"]
    details = usage.get("input_tokens_details", {})
    if not isinstance(details, dict):
        raise ValueError
    cached = details.get("cached_tokens", 0)
    writes = details.get("cache_write_tokens", 0)
    if any(type(n) is not int or n < 0 for n in (inputs, outputs, cached, writes)):
        raise ValueError
    if not 0 < inputs <= count or not 0 < outputs <= maximum or cached + writes > inputs:
        raise ValueError
    price_in, price_out = RATES[model]
    read, write = CACHE_RATES[model]
    actual = (
        (inputs - cached - writes) * price_in + cached * read + writes * write + outputs * price_out
    )
    return actual, inputs, outputs, cached, writes


class OpenAIReview:
    sdk_review = True
    review_workers = 8

    def __init__(self, vertex, key, *, client=None):
        if (
            not isinstance(key, str)
            or not key
            or not key.isascii()
            or not key.isprintable()
            or " " in key
        ):
            raise ValueError("OpenAI credential unavailable")
        self._vertex = vertex
        self._key = key
        workers = os.getenv("READILY_REVIEW_WORKERS", "").strip()
        if workers in {str(n) for n in range(1, MAX_REVIEW_WORKERS + 1)}:
            self.review_workers = int(workers)
        self.budget = vertex.budget
        self.map = vertex.map
        self.vector = vertex.vector
        self.ranker = getattr(vertex, "ranker", None)
        self._headers = {"Authorization": "Bearer " + key}
        self.client = client or httpx.Client(timeout=90, follow_redirects=False, trust_env=False)

    @staticmethod
    def model_for(task):
        return SOL if task == "expand" else ASTRA

    def close(self):
        try:
            self.client.close()
        finally:
            self._vertex.close()

    def investigate(self, case):
        from .agent_review import run

        return run(case, self._key, self.budget)

    def ask(self, task, instructions, payload, schema, *, max_output=2048):
        if type(max_output) is not int or not 0 < max_output <= 8192:
            raise ValueError("Invalid output limit")
        model = self.model_for(task)
        fmt = dict(type="json_schema", name="review", strict=True, schema=_strict(schema))
        request = dict(
            model=model,
            instructions=SYSTEM + "\n" + instructions,
            input=encode(payload),
            text={"format": fmt},
        )
        raw = encode(request)
        if len(raw.encode()) > 130000:
            raise ValueError("Oversized AI input")
        require_safe_text(raw)
        maximum = max_output + (768 if model == SOL else 2048)
        self.budget.preflight(CACHE_RATES[model][1] + maximum * RATES[model][1])
        count = self._request(task, request)
        generation = dict(
            request,
            store=False,
            # Single-shot prompts end in unique project data. Never write an implicit prefix.
            prompt_cache_options={"mode": "explicit"},
            reasoning={"effort": "low" if model == SOL else "medium"},
            max_output_tokens=maximum,
        )
        return self._request(task, generation, count)

    def _request(self, task, body, count=None):
        model = body["model"]
        endpoint = URL + ("/input_tokens" if count is None else "")
        gate = endpoint + "/" + model
        if count is not None:
            maximum = body["max_output_tokens"]
            # Even an unexpected default cache write must fit the reservation.
            reserved = count * CACHE_RATES[model][1] + maximum * RATES[model][1]
        for attempt in range(MAX_RETRIES + 1):
            self._vertex._wait(gate)
            if count is not None:
                reservation = self.budget.hold(task, reserved, wait=5)
                actual = reserved  # Unknown outcomes remain charged at the reserved limit.
                cached = writes = 0
            failed, category, measured = True, "transport", None
            try:
                response = self.client.post(
                    endpoint, json=body, headers=self._headers, follow_redirects=False
                )
                status = response.status_code
                category = f"http_{status}"
                if status in RETRYABLE_STATUS:
                    # Only an explicit throttle is known to be unbilled. Keep
                    # the full hold for a failed generation before reserving again.
                    if status == 429:
                        actual = 0
                    self._vertex._defer(gate, attempt, response.headers.get("Retry-After"))
                    if attempt < MAX_RETRIES:
                        continue
                if status != 200:
                    raise RuntimeError(f"OpenAI rejected request (HTTP {status})")
                category = "invalid_response"
                data = response.json()
                if count is None:
                    tokens = data["input_tokens"]
                    if type(tokens) is not int or not 0 < tokens <= INPUT_LIMIT:
                        raise ValueError
                    return tokens
                if data["model"] != model:
                    raise ValueError
                actual, inputs, outputs, cached, writes = _usage(
                    model, data["usage"], count, maximum
                )
                measured = task, inputs, outputs
                result = _answer(data, body["text"]["format"]["schema"])
                failed = False
                return result
            except CONNECTION_FAILURES:
                actual = 0  # No connection to the provider was established.
                if attempt == MAX_RETRIES:
                    raise RuntimeError("OpenAI connection failed") from None
                self._vertex._defer(gate, attempt)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, RecursionError):
                raise RuntimeError("OpenAI request interrupted or invalid response") from None
            finally:
                if count is not None:
                    self.budget.settle(
                        reserved,
                        actual,
                        failed,
                        task + "_" + category,
                        usage=measured,
                        reservation=reservation,
                        task=task,
                        cached=cached,
                        writes=writes,
                    )

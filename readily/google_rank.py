"""Stateless passage ranking for a single AI-assisted Cloud Run job."""

from math import isfinite
from threading import Event

import httpx

from .privacy import require_safe_text
from .sources import encode
from .vertex import CONNECTION_FAILURES, MAX_RETRIES, RETRYABLE_STATUS

MODEL = "semantic-ranker-default-005"
# The first 100 records per query cost one ranking unit, in microdollars.
UNIT_COST = 1_000


class GoogleRanker:
    name = MODEL

    def __init__(self, project, vertex):
        self.vertex = vertex
        self.url = (
            f"https://us-discoveryengine.googleapis.com/v1/projects/{project}"
            "/locations/us/rankingConfigs/default_ranking_config:rank"
        )
        self.disabled = Event()

    def score(self, query, texts):
        """Return scores in input order. An incomplete permutation invalidates the pass."""
        if self.disabled.is_set() or not query.strip() or not 1 <= len(texts) <= 100:
            raise ValueError("Ranking unavailable or outside the request limits")
        require_safe_text(query, *texts)
        body = encode(
            dict(
                model=MODEL,
                query=query,
                ignoreRecordDetailsInResponse=True,
                records=[dict(id=str(i), content=text) for i, text in enumerate(texts)],
            )
        ).encode()
        vertex = self.vertex
        for attempt in range(MAX_RETRIES + 1):
            vertex._wait(MODEL)
            reservation = vertex.budget.hold("ranking", UNIT_COST)
            actual, failed, category = 0, True, "transport"
            try:
                headers = {
                    "Authorization": f"Bearer {vertex.token()}",
                    "Content-Type": "application/json",
                }
                actual = UNIT_COST
                response = vertex.client.post(
                    self.url, content=body, headers=headers, timeout=12, follow_redirects=False
                )
                status = response.status_code
                category = f"http_{status}"
                if 400 <= status < 500:
                    actual = 0
                if status in (403, 404):
                    # Don't repeatedly hit a disabled API or an unavailable model.
                    self.disabled.set()
                if status in RETRYABLE_STATUS:
                    vertex._defer(MODEL, attempt, response.headers.get("Retry-After"))
                    if attempt < MAX_RETRIES:
                        continue
                if status != 200:
                    raise RuntimeError(f"Google ranking HTTP {status}")
                category = "invalid_response"
                records = response.json()["records"]
                if not isinstance(records, list) or len(records) != len(texts):
                    raise ValueError
                by_id = {record["id"]: record["score"] for record in records}
                scores = [by_id[str(i)] for i in range(len(texts))]
                if not all(type(s) in (float, int) and 0 <= s <= 1 and isfinite(s) for s in scores):
                    raise ValueError
                failed = False
                return scores
            except CONNECTION_FAILURES:
                actual = 0
                if attempt == MAX_RETRIES:
                    raise RuntimeError("Google ranking connection failed") from None
                vertex._defer(MODEL, attempt)
            except (httpx.HTTPError, KeyError, TypeError, ValueError, RecursionError):
                raise RuntimeError("Google ranking unavailable or malformed") from None
            finally:
                vertex.budget.settle(
                    UNIT_COST,
                    actual,
                    failed,
                    "ranking_" + category,
                    reservation=reservation,
                    task="ranking",
                )

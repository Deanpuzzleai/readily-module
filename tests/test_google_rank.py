"""Google Ranking API contract with a real job allowance and an in-memory transport."""

import json

import httpx
import pytest

from readily import vertex


@pytest.fixture
def provider(monkeypatch):
    requests, replies = [], []

    def respond(request):
        requests.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(vertex.time, "sleep", lambda _: None)
    client = httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True)
    job = vertex.VertexReview("test", 1, token=lambda: "test-token", client=client)
    yield job, requests, replies
    job.close()
    assert job.budget.reserved == 0


def ranked(*scores):
    records = [{"id": str(i), "score": s} for i, s in enumerate(scores)]
    return httpx.Response(200, json={"records": records[::-1]})


@pytest.mark.parametrize("size", [2, 100])
def test_one_request_per_query_returns_scores_in_original_passage_order(provider, size):
    job, requests, replies = provider
    texts = [f"Passage {i}" for i in range(size)]
    scores = [i / (size - 1) for i in range(size)]
    replies.append(ranked(*scores))
    assert job.ranker.score("filing deadline", texts) == scores
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == (
        "https://us-discoveryengine.googleapis.com/v1/projects/test"
        "/locations/us/rankingConfigs/default_ranking_config:rank"
    )
    assert request.headers["Authorization"] == "Bearer test-token"
    assert json.loads(request.content) == {
        "model": "semantic-ranker-default-005",
        "query": "filing deadline",
        "ignoreRecordDetailsInResponse": True,
        "records": [{"id": str(i), "content": text} for i, text in enumerate(texts)],
    }
    assert job.budget.stats()["estimatedUSDByStage"] == {"ranking": 0.001}


@pytest.mark.parametrize(
    "query,texts",
    [
        ("   ", ["valid"]),
        ("term", []),
        ("term", ["excerpt"] * 101),
        ("https://example.org/?token=test", ["valid"]),
        ("term", ["valid", "https://example.org/?access_\ntoken=test"]),
    ],
)
def test_invalid_or_sensitive_input_never_leaves_the_job(provider, query, texts):
    job, requests, _ = provider
    with pytest.raises(ValueError):
        job.ranker.score(query, texts)
    assert not requests and not job.budget.stats()["calls"]


@pytest.mark.parametrize(
    "records",
    [
        [],
        [{"id": "0", "score": 1}] * 2,
        [{"id": "0", "score": 1}, {"id": "2", "score": 0}],
        [{"id": "0", "score": 1}, {"id": "1"}],
        [{"id": "0", "score": 1}, {"id": 1, "score": 0}],
        *[[{"id": "0", "score": 1}, {"id": "1", "score": s}] for s in (True, -1, 1.1, "1", None)],
    ],
)
def test_incomplete_or_malformed_ranking_is_not_used(provider, records):
    job, requests, replies = provider
    replies.append(httpx.Response(200, json={"records": records}))
    with pytest.raises(RuntimeError, match="malformed"):
        job.ranker.score("term", ["a", "b"])
    assert len(requests) == 1 and job.budget.spent == 1_000
    assert job.budget.stats()["failedAttempts"] == {"ranking_invalid_response": 1}


@pytest.mark.parametrize("status,charged", [(429, 1_000), (503, 2_000)])
def test_transient_failure_retries_identical_request_and_accounts_for_both_attempts(
    provider, status, charged
):
    job, requests, replies = provider
    replies.extend([httpx.Response(status), ranked(0.25)])
    assert job.ranker.score("term", ["a"]) == [0.25]
    first, retry = requests
    assert first.content == retry.content
    assert job.budget.spent == charged
    assert job.budget.stats()["failedAttempts"] == {f"ranking_http_{status}": 1}


@pytest.mark.parametrize("status", [403, 404])
def test_unavailable_service_is_skipped_for_later_items_in_the_job(provider, status):
    job, requests, replies = provider
    replies.append(httpx.Response(status))
    with pytest.raises(RuntimeError, match=str(status)):
        job.ranker.score("term", ["a"])
    with pytest.raises(ValueError):
        job.ranker.score("other", ["b"])
    assert len(requests) == 1 and not job.budget.spent


def test_no_third_attempt_or_redirect_and_no_replay_after_ambiguous_timeout(provider):
    job, requests, replies = provider
    replies.extend(
        [
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(307, headers={"Location": "https://example.org/"}),
            httpx.ReadTimeout("private"),
        ]
    )
    for expected in ("503", "307", "unavailable"):
        with pytest.raises(RuntimeError, match=expected):
            job.ranker.score("term", ["a"])
    assert len(requests) == 4 and job.budget.spent == 4_000


def test_insufficient_budget_stops_retry_before_transmission(provider):
    job, requests, replies = provider
    job.budget = vertex.Allowance(0.001)
    replies.append(httpx.Response(503))
    with pytest.raises(RuntimeError, match="budget"):
        job.ranker.score("term", ["a"])
    assert len(requests) == 1 and job.budget.capped and job.budget.spent == 1_000

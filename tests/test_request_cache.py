from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from readily.assisted import SELECTION
from readily.openai_review import OpenAIReview
from readily.request_cache import CachedReview
from readily.vertex import Allowance


def fake():
    class Review:
        def model_for(self, task):
            return "model-a"

    client = Review()
    client.budget = Allowance(1)
    client.map = map
    client.vector = Mock(return_value=np.ones(1))
    client.ask = Mock(return_value={"passages": [{"id": 1, "checks": [1]}]})
    return client


def ask(client, *, wording="Seal the box.", instructions="Check.", maximum=800):
    return client.ask(
        "select",
        instructions,
        {"checks": [[1, "Seal?"]], "passages": [[1, wording]]},
        SELECTION,
        max_output=maximum,
    )


def test_inflight_coalesces_and_returns_independent_nested_copies():
    client = fake()
    review = CachedReview(client)
    started, release = Event(), Event()

    def generate(*_, **kwargs):
        started.set()
        assert release.wait(4)
        return client.ask.return_value

    client.ask.side_effect = generate
    with ThreadPoolExecutor(8) as pool:
        calls = [pool.submit(ask, review) for _ in range(8)]
        assert started.wait(3)
        release.set()
        results = [call.result() for call in calls]
    results[0]["passages"][0]["checks"].clear()
    assert all(r["passages"][0]["checks"] == [1] for r in results[1:])
    assert client.ask.call_count == 1
    assert review.stats()["responseCacheHits"] == {"select": 7}


def test_failures_and_invalid_references_never_freeze():
    client = fake()
    client.ask.side_effect = [
        ValueError("provider unavailable"),
        {},
        {"passages": [{"id": 2, "checks": [1]}]},
        {"passages": [{"id": 1, "checks": [9]}]},
        {"passages": []},
    ]
    review = CachedReview(client)
    with pytest.raises(ValueError):
        ask(review)
    for _ in range(3):
        ask(review)
    assert ask(review) == ask(review) == {"passages": []}
    assert client.ask.call_count == 5


def test_job_boundaries_and_request_parameters_prevent_false_cache_hits():
    client = fake()
    review = CachedReview(client)
    ask(review)
    ask(review)
    assert client.ask.call_count == 1
    ask(CachedReview(client))
    assert client.ask.call_count == 2
    ask(review, wording="Do not seal the box.")
    ask(review, instructions="Check again.")
    ask(review, maximum=801)
    client.model_for = lambda task: "model-b"
    ask(review)
    assert client.ask.call_count == 6


def test_worker_review_configuration_is_preserved():
    class Provider(SimpleNamespace):
        review_workers = 4
        sdk_review = True

        @staticmethod
        def model_for(task):
            return "search" if task == "expand" else "review"

    wrapped = CachedReview(Provider(budget=Allowance(1), map=map, vector=Mock()))
    assert wrapped.sdk_review and wrapped.review_workers == 4
    assert wrapped.model_for("expand") == "search"
    assert wrapped.model_for("contrast") == "review"


@pytest.mark.parametrize(
    "setting,expected",
    [(None, 8), ("1", 1), ("12", 12), ("0", 8), ("13", 8), ("invalid", 8)],
)
def test_worker_count_is_scoped_to_openai_job(monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv("READILY_REVIEW_WORKERS", raising=False)
    else:
        monkeypatch.setenv("READILY_REVIEW_WORKERS", setting)
    vertex = fake()
    review = CachedReview(OpenAIReview(vertex, "test-key", client=Mock()))
    assert review.review_workers == expected
    assert CachedReview(vertex).review_workers == 10

"""Cloud jobs require both deployment configuration and a per-project opt-in."""

from unittest.mock import Mock

import pytest

from readily import vertex
from readily.cloud_worker import review_client
from readily.openai_review import OpenAIReview


def test_worker_model_opt_in_is_project_scoped(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test")
    monkeypatch.setenv("READILY_OPENAI", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    base = Mock()
    monkeypatch.setattr(vertex, "VertexReview", base)
    assert review_client(2) is base.return_value
    client = review_client(2, openai=True)
    assert isinstance(client, OpenAIReview)
    assert client.sdk_review is True
    assert client.vector is base.return_value.vector
    assert client.budget is base.return_value.budget
    client.close()
    base.return_value.close.assert_called_once()
    assert review_client(2) is base.return_value


def test_unconfigured_worker_refuses_openai_without_silent_provider_switch(monkeypatch):
    base = Mock()
    monkeypatch.setattr(vertex, "VertexReview", base)
    monkeypatch.delenv("READILY_OPENAI", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    with pytest.raises(RuntimeError, match="disabled"):
        review_client(1, openai=True)
    monkeypatch.setenv("READILY_OPENAI", "1")
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="unavailable"):
        review_client(1, openai=True)
    base.assert_not_called()

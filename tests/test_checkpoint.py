"""Pause, continue and cancel with synthetic documents and a local provider."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from readily import assisted
from readily import project_worker as worker
from readily.embeddings import DIM
from readily.project_store import SCHEMA, connect, progress, status
from readily.projects import initial_state
from readily.sources import digest, encode
from readily.vertex import Allowance


@pytest.fixture
def review(tmp_path, monkeypatch):
    texts = {
        "policy": "Policy: AA.1000\nTitle: Loans\nStaff must contact borrowers within one day.",
        "form": "1. Does the plan contact borrowers?\n2. What is the deadline for contact?",
        "guide": "Staff must contact borrowers within one day.",
    }
    monkeypatch.setattr(worker, "_extract", lambda raw: [raw.decode()])
    with connect(tmp_path, create=True) as db:
        db.executescript(SCHEMA)
        state = dict(initial_state("review", "Loans"), status="queued", documents=len(texts))
        db.execute("INSERT INTO state(payload) VALUES (?)", (encode(state),))
        for role, text in texts.items():
            pdf = tmp_path / (role + ".pdf")
            pdf.write_text(text, encoding="utf8")
            db.execute(
                "INSERT INTO files(id,role,name,sha,size) VALUES (?,?,?,?,?)",
                (role, role, pdf.name, digest(pdf), pdf.stat().st_size),
            )
        db.commit()
        yield db


def test_early_pause_cleanly_rebuilds_partial_index(review, tmp_path):
    def stop():
        if review.execute("SELECT 1 FROM terms").fetchone():
            raise worker.InterruptedReview()

    with pytest.raises(worker.InterruptedReview):
        worker.process(tmp_path, tmp_path, review, control=stop)
    assert not status(review).get("checkpoint")
    chunks = review.execute("SELECT count(*) FROM terms").fetchone()[0]
    progress(review, status="queued")
    worker.process(tmp_path, tmp_path, review)
    assert status(review)["status"] == "complete"
    assert review.execute("SELECT count(*) FROM terms").fetchone()[0] == chunks


@pytest.mark.parametrize("model_available", [True, False])
def test_prepared_review_reuses_ordered_vectors_and_skips_published_rows(
    review, tmp_path, monkeypatch, model_available
):
    vector = np.ones(DIM, dtype="<f4")
    ai = SimpleNamespace(
        review_workers=1,
        vector=Mock(return_value=vector),
        map=lambda fn, rows, **kwargs: list(map(fn, rows)),
        ask=Mock(return_value={"rows": [], "uncertain": []}),
        budget=Allowance(1),
    )
    visits = []

    def investigate(db, item, ai, vectors, ranker, ranges):
        visits.append(item["checks"][0]["id"])
        assert vectors.locs and isinstance(vectors.locs[0], tuple)
        np.testing.assert_array_equal(vectors.matrix[0], vector)
        return dict(
            item, evidence=[], analysis={"status": "partial" if len(visits) == 1 else "complete"}
        )

    def stop():
        if status(review)["forms"]:
            raise worker.InterruptedReview()

    monkeypatch.setattr(assisted, "investigate", investigate)
    with pytest.raises(worker.InterruptedReview):
        worker.process(tmp_path, tmp_path, review, ai=ai, control=stop)
    assert visits == ["form1.1"]
    assert status(review)["checkpoint"]
    assert ai.vector.called and ai.ask.called
    ai.vector.side_effect = ai.ask.side_effect = AssertionError("Repeated a paid preparation call")
    monkeypatch.setattr(worker, "_extract", Mock(side_effect=AssertionError("Reparsed PDF")))
    progress(review, status="queued")
    worker.process(tmp_path, tmp_path, review, ai=ai if model_available else None)
    state = status(review)
    assert state["status"] == "complete" and state["done"] == 3
    if model_available:
        assert visits == ["form1.1", "guide1.1", "form2.1"]
        assert state["incompleteItems"] == 1
    else:
        assert visits == ["form1.1"]
        assert state["incompleteItems"] == 3 and state["unavailableItems"] == 2
        last = json.loads(review.execute("SELECT item FROM results WHERE seq=3").fetchone()[0])
        assert "regulatoryContext" not in last
        assert last["analysis"]["status"] == "unavailable"
        assert "wording matches" in last["analysis"]["note"]
    assert [
        (kind, json.loads(raw)["number"])
        for kind, raw in review.execute("SELECT kind,item FROM results ORDER BY seq")
    ] == [("forms", 1), ("guides", 1), ("forms", 2)]


def test_last_item_stop_wins_against_completion(review, tmp_path):
    def stop():
        if status(review)["forms"] == 2:
            raise worker.InterruptedReview()

    with pytest.raises(worker.InterruptedReview):
        worker.process(tmp_path, tmp_path, review, control=stop)
    assert status(review)["status"] != "complete"
    progress(review, status="queued")
    worker.process(tmp_path, tmp_path, review)
    assert status(review)["status"] == "complete"
    assert review.execute("SELECT count(*) FROM results").fetchone()[0] == 3

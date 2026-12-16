"""Spending holds must survive worker interruptions and settle only once."""

from copy import deepcopy

import pytest

from readily import cloud_store

EXECUTION = "readily-worker-xyz12"
OWNER = "a" * 32


@pytest.fixture
def store(cloud_workspace, monkeypatch):
    monkeypatch.setenv("READILY_AI_TOTAL", "0.50")
    monkeypatch.setenv("READILY_AI_LIMIT", "0.20")
    monkeypatch.setenv("CLOUD_RUN_EXECUTION", EXECUTION)
    return cloud_workspace


def reserve(store):
    key = store.create("Confidential", True)["id"]
    store.ref(key).update({"state.status": "processing"})
    assert store.allowance(key, reservation=OWNER) == 0.20
    return key


def test_stale_holds_cannot_be_released_by_another_worker(store):
    key = reserve(store)
    store.ref(key).update({"heldAt": "2025-01-01T00:00:00+00:00"})
    records = deepcopy(store.db.records)
    assert store.allowance(key, reservation="different") == 0
    store.allowance(key, 0, reservation="different")
    store.allowance(key, 0)
    assert store.db.records == records
    assert store.ai_remaining() == 0.30


def test_resuming_does_not_reset_the_project_allowance(store, monkeypatch):
    from fastapi import HTTPException

    key = reserve(store)
    store.control(key, "pause")
    store.allowance(key, 125_000, reservation=OWNER)
    store.finish_stop(key)
    assert store.control(key, "resume")[1]
    store.transition(key, "queued", "processing", "Reading PDFs", "Resuming")
    assert store.allowance(key, reservation="next") == 0.075
    store.control(key, "pause")
    store.allowance(key, 75_000, reservation="next")
    store.finish_stop(key)
    assert store.ai_remaining() == 0.30
    assert store.ref(key).get().to_dict()["charged"] == 200_000
    with pytest.raises(HTTPException) as e:
        store.control(key, "resume")
    assert e.value.status_code == 409


def test_operator_job_keeps_the_default_ledger_intact_even_on_reconciliation(store, monkeypatch):
    monkeypatch.setenv("READILY_METER", "special")
    key = reserve(store)
    monkeypatch.delenv("READILY_METER")
    assert store.ai_remaining() == 0.50
    assert store.reconcile_hold(
        key, OWNER, EXECUTION, completed_at=cloud_store.timestamp(), confirmed_micros=15_000
    )
    assert store.ai_remaining() == 0.50
    monkeypatch.setenv("READILY_METER", "special")
    assert store.ai_remaining() == 0.485


def test_invalid_execution_identifier_is_discarded_while_spend_is_rounded_up(store, monkeypatch):
    monkeypatch.setenv("CLOUD_RUN_EXECUTION", "unexpected/value")
    key = reserve(store)
    assert store.ref(key).get().to_dict()["execution"] is None
    assert "unexpected/value" not in str(store.db.records)
    store.allowance(key, 13.8, reservation=OWNER)
    assert store.ref(key).get().to_dict()["charged"] == 14
    assert store.ref(key).get().to_dict()["hold"] == 0


@pytest.mark.parametrize("status", ["processing", "complete"])
def test_exact_terminal_reconciliation_is_idempotent_and_preserves_other_holds(store, status):
    key = reserve(store)
    store.ref(key).update({"state.status": status})
    other = store.create("Second", True)["id"]
    assert store.allowance(other, reservation="other") == 0.20
    kwargs = dict(completed_at=cloud_store.timestamp(), confirmed_micros=15_000)
    assert store.reconcile_hold(key, OWNER, EXECUTION, **kwargs)
    assert not store.reconcile_hold(key, OWNER, EXECUTION, **kwargs)
    store.allowance(key, 0, reservation=OWNER)
    project = store.ref(key).get().to_dict()
    assert project["state"]["status"] == ("failed" if status == "processing" else status)
    assert project["reconciled"] and project["hold"] == 0 and project["charged"] == 15_000
    assert store.ai_remaining() == 0.285
    assert store.ref(other).get().to_dict()["hold"] == 200_000


def test_reject_wrong_execution_unverified_spend_or_invalid_meter(store):
    key = reserve(store)
    receipt = dict(
        reservation=OWNER,
        execution=EXECUTION,
        completed_at=cloud_store.timestamp(),
        confirmed_micros=0,
    )
    assert not store.reconcile_hold(key, **{**receipt, "reservation": "wrong"})
    for bad in (
        {"execution": "different"},
        {"completed_at": "2020-01-01T00:00:00Z"},
        {"completed_at": "2100-01-01T00:00:00Z"},
        {"confirmed_micros": None},
        {"confirmed_micros": False},
        {"confirmed_micros": -1},
        {"confirmed_micros": 200_001},
    ):
        with pytest.raises(ValueError):
            store.reconcile_hold(key, **{**receipt, **bad})
    assert store.ai_remaining() == 0.30
    store.db.collection("meter").document("inference").set({"used": 199_999})
    with pytest.raises(ValueError):
        store.reconcile_hold(key, **receipt)
    assert store.ref(key).get().to_dict()["hold"] == 200_000


@pytest.mark.parametrize("action,target", [("pause", "paused"), ("cancel", "cancelled")])
def test_terminal_reconciliation_finishes_requested_stop(store, action, target):
    from fastapi import HTTPException

    key = reserve(store)
    store.control(key, action)
    assert store.reconcile_hold(
        key, OWNER, EXECUTION, completed_at=cloud_store.timestamp(), confirmed_micros=10_000
    )
    state = store.ref(key).get().to_dict()["state"]
    assert state["status"] == target and state["canResume"] == (action == "pause")
    if action == "pause":
        assert store.control(key, "resume")[1]
        store.transition(key, "queued", "processing", "Reading PDFs", "Resuming")
        assert store.allowance(key, reservation="next") == 0.19
        store.ref(key).update({"state.status": "complete"})
        # The previous execution's completion time cannot release the new worker's hold.
        with pytest.raises(HTTPException) as exc:
            store.delete_project(key)
        assert exc.value.status_code == 409

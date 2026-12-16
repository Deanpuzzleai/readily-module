"""Local analysis commands and checkpoints, exercised without network access."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from fastapi import FastAPI

from readily import project_worker, projects
from readily.project_store import connect, progress, worker_lock

pytestmark = pytest.mark.anyio


@pytest.fixture
async def review(tmp_path):
    submitted = []
    app = FastAPI()
    app.include_router(projects.router(tmp_path / "projects", tmp_path, launch=submitted.append))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        created = await client.post("/api/projects", json={"name": "Review"})
        url = "/api/projects/" + created.json()["id"]
        for role in ("policy", "form"):
            result = await client.put(
                url + "/files",
                params={"role": role, "name": role + ".pdf"},
                content=b"%PDF-" + role.encode(),
                headers={"content-type": "application/pdf"},
            )
            assert result.status_code == 201
        assert (await client.post(url + "/start")).status_code == 202
        yield client, url, submitted


async def test_queue_commands_preserve_uploads_and_only_resume_once(review):
    client, url, submitted = review
    assert (
        await client.post(url + "/pause", headers={"origin": "https://other"})
    ).status_code == 403
    paused = (await client.post(url + "/pause")).json()
    assert paused["status"] == "paused" and paused["canResume"] and paused["resumeNote"]
    assert (await client.post(url + "/pause")).json() == paused
    # A previously queued worker can still wake up after the pause.
    project_worker.run(submitted[0], submitted[0].parent)
    assert (await client.get(url)).json()["project"] == paused
    first, second = await asyncio.gather(client.post(url + "/resume"), client.post(url + "/resume"))
    assert first.json()["status"] == second.json()["status"] == "queued" and len(submitted) == 2
    cancelled = (await client.post(url + "/cancel")).json()
    assert cancelled["status"] == "cancelled" and not cancelled["canResume"]
    assert (await client.post(url + "/cancel")).json() == cancelled
    assert (await client.post(url + "/resume")).status_code == 409
    assert len((await client.get(url + "/files")).json()["files"]) == 2


@pytest.mark.parametrize("action", ["resume", "cancel"])
async def test_stop_during_analysis_keeps_results_and_reuses_prepared_tasks(
    review, monkeypatch, action
):
    client, url, submitted = review
    folder = submitted[0]
    ready, release = Event(), Event()
    append = project_worker.append

    def hold_after_first(db, kind, row):
        append(db, kind, row)
        if row["number"] == 1:
            ready.set()
            assert release.wait(10)

    def extract(data):
        if data == b"%PDF-policy":
            return ["Staff shall record each appeal within five working days."]
        return ["1. Does the plan record each appeal?\n2. How are appeal deadlines extended?"]

    monkeypatch.setattr(project_worker, "_extract", extract)
    monkeypatch.setattr(project_worker, "append", hold_after_first)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(project_worker.run, folder, folder.parent)
        try:
            assert ready.wait(10)
            assert (await client.post(url + "/pause")).json()["status"] == "pausing"
            assert (await client.post(url + "/resume")).status_code == 409
            if action == "cancel":
                assert (await client.post(url + "/cancel")).json()["status"] == "cancelling"
        finally:
            release.set()
        work.result(timeout=10)
    state = (await client.get(url)).json()
    assert state["cursor"] == state["project"]["forms"] == 1 and state["base"]
    assert state["project"]["status"] == ("paused" if action == "resume" else "cancelled")
    events = (await client.get(url + "/events")).text
    assert json.loads(events.removeprefix("data: ")) == state
    if action == "cancel":
        assert (await client.post(url + "/resume")).status_code == 409
        return
    assert state["project"]["canResume"]
    assert (await client.post(url + "/resume")).json()["status"] == "queued"
    assert submitted == [folder, folder]
    monkeypatch.setattr(project_worker, "_extract", lambda _: pytest.fail("reparsed input"))
    project_worker.run(folder, folder.parent)
    done = (await client.get(url)).json()
    assert done["project"]["status"] == "complete" and done["cursor"] == 2
    assert done["forms"][:1] == state["forms"] and done["forms"][1]["number"] == 2
    assert (await client.post(url + "/cancel")).status_code == 409


async def test_restart_settles_only_abandoned_commands(review):
    client, url, submitted = review
    folder = submitted[0]
    with connect(folder) as db:
        progress(db, status="pausing")
    with worker_lock(folder) as acquired:
        assert acquired
        projects.router(folder.parent, folder.parent.parent, launch=submitted.append)
        assert (await client.get(url)).json()["project"]["status"] == "pausing"
    projects.router(folder.parent, folder.parent.parent, launch=submitted.append)
    assert (await client.get(url)).json()["project"]["status"] == "paused"
    assert (await client.post(url + "/cancel")).json()["status"] == "cancelled"
    assert submitted == [folder]


async def test_legacy_results_without_a_plan_cannot_be_resumed(review):
    client, url, submitted = review
    with connect(submitted[0]) as db:
        progress(db, status="processing", forms=1, done=1)
        assert (await client.post(url + "/pause")).json()["status"] == "pausing"
        progress(db, detail="Finishing current item")
        projects.stopped(db)
    paused = (await client.get(url + "?after=1")).json()["project"]
    assert paused["status"] == "paused" and not paused["canResume"] and paused["resumeNote"]
    assert (await client.post(url + "/resume")).status_code == 409
    assert len(submitted) == 1

"""Permanent deletion of isolated, synthetic local projects."""

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from readily import projects
from readily.project_store import connect, progress, worker_lock

pytestmark = pytest.mark.anyio
BASE = "/api/projects"


@pytest.fixture
async def project(tmp_path):
    app = FastAPI()
    root = tmp_path / "projects"
    app.include_router(projects.router(root, tmp_path, launch=lambda folder: None))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        key = (await client.post(BASE, json={"name": "Review"})).json()["id"]
        yield client, f"{BASE}/{key}", root / key


@pytest.mark.parametrize("state", ["cancelled", "paused", "complete", "failed", "deleting"])
async def test_delete_removes_only_selected_project(project, state):
    client, url, folder = project
    other = (await client.post(BASE, json={"name": "Review"})).json()["id"]
    with connect(folder) as db:
        progress(db, status=state)
    (folder / "source.pdf").write_bytes(b"%PDF-synthetic")
    (folder / "index").mkdir()
    (folder / "index" / "embeddings").write_bytes(b"vectors")
    assert (await client.delete(url)).status_code == 409
    assert (await client.delete(url + "/permanent")).status_code == 204
    assert not folder.exists()
    assert (await client.delete(url + "/permanent")).status_code == 404
    assert (await client.get(url)).status_code == 404
    assert (await client.get(f"{BASE}/{other}")).status_code == 200


@pytest.mark.parametrize("state", ["uploading", "queued", "processing", "pausing", "cancelling"])
async def test_active_and_uploading_projects_are_protected(project, state):
    client, url, folder = project
    with connect(folder) as db:
        progress(db, status=state)
    assert (await client.delete(url + "/permanent")).status_code == 409
    assert (await client.get(url)).json()["project"]["status"] == state
    if state == "uploading":
        assert (await client.delete(url)).status_code == 204
        assert not folder.exists()


async def test_delete_waits_for_worker_and_excludes_resume(project):
    client, url, folder = project
    with connect(folder) as db:
        progress(db, status="paused", canResume=True)
    with worker_lock(folder) as held:
        assert held
        assert (await client.delete(url + "/permanent")).status_code == 409
    delete, resume = await asyncio.gather(
        client.delete(url + "/permanent"), client.post(url + "/resume")
    )
    if delete.status_code == 204:
        assert resume.status_code == 404 and not folder.exists()
    else:
        assert delete.status_code == 409 and resume.json()["status"] == "queued"


async def test_locked_file_leaves_retryable_deletion(project, monkeypatch):
    client, url, folder = project
    with connect(folder) as db:
        progress(db, status="paused", canResume=True)
    pdf = folder / "source.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    unlink = Path.unlink

    def locked(path, **kwargs):
        if path == pdf:
            raise PermissionError
        return unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        assert (await client.delete(url + "/permanent")).status_code == 503
    state = (await client.get(BASE)).json()["projects"][0]
    assert state["status"] == "deleting" and not state["canResume"]
    for suffix in ("", "/events", "/files"):
        assert (await client.get(url + suffix)).status_code == 404
    assert (await client.post(url + "/search", json={"q": "criteria"})).status_code == 404
    assert (await client.post(url + "/resume")).status_code == 409
    assert (await client.delete(url + "/permanent")).status_code == 204
    assert not folder.exists()


async def test_rejects_aliases_and_cross_site_requests(project, monkeypatch):
    client, url, folder = project
    with connect(folder) as db:
        progress(db, status="cancelled")
    foreign = {"origin": "https://other"}
    assert (await client.delete(url + "/permanent", headers=foreign)).status_code == 403
    alias = folder.parent / ("d" * 32)
    alias.mkdir()
    (alias / "project.sqlite").write_bytes((folder / "project.sqlite").read_bytes())
    for key in (alias.name, "invalid", "%2e%2e"):
        assert (await client.delete(f"{BASE}/{key}/permanent")).status_code == 404
    # Simulate a symlink without requiring Windows developer mode.
    is_link = Path.is_symlink
    (folder / "worker.sqlite").touch()
    for target in (folder, folder / "project.sqlite", folder / "worker.sqlite"):
        monkeypatch.setattr(Path, "is_symlink", lambda p, link=target: p == link or is_link(p))
        assert (await client.delete(url + "/permanent")).status_code == 404
    assert (folder / "project.sqlite").exists()

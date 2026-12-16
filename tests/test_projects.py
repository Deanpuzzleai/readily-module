"""Project HTTP contract with synthetic upload bytes, no subprocess or model calls."""

import httpx
import pytest
from fastapi import FastAPI

from readily import projects
from readily.project_store import append, connect, progress, worker_lock
from readily.sources import encode

pytestmark = pytest.mark.anyio
BASE = "/api/projects"
PDF = b"%PDF-1.7\nsynthetic upload\n%%EOF"


@pytest.fixture
async def api(tmp_path):
    submitted = []
    root = tmp_path / "projects"
    app = FastAPI()
    app.include_router(projects.router(root, tmp_path, launch=submitted.append))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        yield client, root, submitted


async def create(client, name="New review"):
    response = await client.post(
        BASE, json={"name": f"  {name}  "}, headers={"origin": "http://local"}
    )
    assert response.status_code == 201
    state = response.json()
    assert state["name"] == name and state["status"] == "uploading" and state["documents"] == 0
    return BASE + "/" + state["id"]


async def put(client, url, role="policy", name="Review.PDF", data=PDF, mime="application/pdf"):
    return await client.put(
        url + "/files",
        params={"name": name, "role": role},
        content=data,
        headers={"content-type": mime},
    )


async def test_same_origin_and_project_name_validation(api):
    client, root, _ = api
    for headers in (
        {"origin": "http://elsewhere"},
        {"origin": "null"},
        {"sec-fetch-site": "cross-site"},
    ):
        assert (await client.get(BASE, headers=headers)).status_code == 403
        assert (await client.post(BASE, json={"name": "test"}, headers=headers)).status_code == 403
    for name in ("", "   ", "x" * 101, "line\nbreak", "https://example.invalid/?key=discard", 5):
        assert (await client.post(BASE, json={"name": name})).status_code == 400
    assert (await client.post(BASE, content=b"name")).status_code == 415
    assert (await client.post(BASE, json={"name": "x" * 4097})).status_code == 413
    assert not list(root.iterdir())


async def test_invalid_uploads_leave_no_partial_files(api):
    client, root, _ = api
    url = await create(client)
    for name in (
        "../secret.pdf",
        r"..\secret.pdf",
        "C:escaped.pdf",
        "line\nbreak.pdf",
        "a" * 252 + ".pdf",
        "note.txt",
    ):
        assert (await put(client, url, name=name)).status_code == 400
    assert (await put(client, url, role="other")).status_code == 400
    assert (await put(client, url, data=b"This is plain text")).status_code == 400
    assert (await put(client, url, mime="text/plain")).status_code == 400
    assert (await client.get(BASE + "/%2e%2e")).status_code == 404
    assert (await client.get(BASE + "/" + "0" * 32)).status_code == 404
    assert not list(root.rglob("*.pdf")) and not list(root.rglob("*.part"))
    assert (await client.get(url)).json()["project"]["documents"] == 0


async def test_upload_bytes_file_count_and_project_limits(api, monkeypatch):
    client, root, _ = api
    url = await create(client)
    monkeypatch.setattr(projects, "MAX_FILE", len(PDF))
    assert (await put(client, url, data=PDF + b"x")).status_code == 413
    assert (await put(client, url)).status_code == 201
    monkeypatch.setattr(projects, "MAX_PROJECT", 2 * len(PDF) - 1)
    assert (await put(client, url, role="guide")).status_code == 413
    monkeypatch.setattr(projects, "MAX_PROJECT", 2 * len(PDF))
    monkeypatch.setattr(projects, "MAX_FILES", 1)
    assert (await put(client, url, role="guide")).status_code == 413
    monkeypatch.setattr(projects, "MAX_FILES", 2)
    assert (await put(client, url, role="guide")).status_code == 201
    assert len(list(root.rglob("*.pdf"))) == 2 and not list(root.rglob("*.part"))


async def test_file_inventory_tracks_same_names_in_separate_folders_and_legacy_projects(api):
    client, root, _ = api
    url, other = await create(client), await create(client)
    for data in (PDF, PDF + b"v2"):
        assert (await put(client, url, data=data)).status_code == 201
    rows = (await client.get(url + "/files")).json()["files"]
    assert len({r["id"] for r in rows}) == 2
    assert {r["size"] for r in rows} == {len(PDF), len(PDF) + 2}
    for row in rows:
        assert row["name"] == "Review.PDF" and row["role"] == "policy"
        assert row["uploadedAt"].endswith("+00:00") and row["eligible"] is None
        assert "sha" not in row and "meta" not in row
    assert (await client.get(other + "/files")).json() == {"files": []}
    with connect(root / url.split("/")[-1]) as db:
        db.execute("ALTER TABLE files DROP COLUMN uploaded_at")
    assert all(r["uploadedAt"] is None for r in (await client.get(url + "/files")).json()["files"])
    assert (await put(client, url, role="guide")).status_code == 201


async def test_draft_discard_and_duplicate_detection_are_project_local(api):
    client, root, submitted = api
    first, second = await create(client), await create(client)
    one = await put(client, first)
    assert one.status_code == 201
    assert (await put(client, first, name="same bytes.pdf")).status_code == 409
    assert (await put(client, first, role="apl")).status_code == 201
    assert (await put(client, second)).status_code == 201
    assert (await client.get(BASE)).json() == {"projects": []}
    assert (await client.delete(first)).status_code == 204
    assert (await client.get(first)).status_code == 404
    assert (await client.get(second)).json()["project"]["documents"] == 1
    assert len(list(root.rglob("*.pdf"))) == 1 and not submitted


@pytest.mark.parametrize("source", ["form", "guide", "apl"])
async def test_submit_requires_policy_and_source_then_freezes_uploads(api, source):
    client, root, submitted = api
    url = await create(client)
    assert (await client.post(url + "/start")).status_code == 400
    first = "policy" if source == "guide" else source
    assert (await put(client, url, role=first)).status_code == 201
    assert (await client.post(url + "/start")).status_code == 400
    assert not submitted
    assert (
        await put(client, url, role=source if first == "policy" else "policy")
    ).status_code == 201
    start = await client.post(url + "/start")
    assert start.status_code == 202
    state = start.json()
    assert state["status"] == "queued" and state["documents"] == 2
    assert (await client.post(url + "/start")).json() == state
    assert submitted == [root / state["id"]]
    assert (await client.get(BASE)).json()["projects"] == [state]
    assert (await put(client, url, data=PDF + b"anything")).status_code == 409
    assert (await client.delete(url)).status_code == 409


async def test_append_and_resume_return_only_committed_items_from_this_project(api):
    client, _, submitted = api
    url = await create(client)
    other = await create(client)
    doc = (await put(client, url)).json()["id"]
    await put(client, url, "guide")
    await client.post(url + "/start")
    initial = (await client.get(url)).json()
    assert initial["cursor"] == 0 and not initial["forms"] and not initial["guideReviews"]
    for cursor in (-1, 2**31):
        assert (await client.get(url, params={"after": cursor})).status_code == 400
    base = {"schema": "evidence-v1", "guide": {"ledger": []}}
    form = {"number": 1, "question": "First question?"}
    guide = {"number": 1, "question": "A guide candidate"}
    pages = f"/documents/{doc}/pages/1"
    original = f"/documents/{doc}/pdf"
    assert (await client.get(url + pages)).status_code == 404
    with connect(submitted[0]) as db:
        db.execute("UPDATE state SET overview=?", (encode(base),))
        db.execute(
            "UPDATE files SET meta=? WHERE id=?",
            (encode({"eligible": True, "restricted": False}), doc),
        )
        db.execute("INSERT INTO pages(doc,page,text) VALUES(?,1,'From project one')", (doc,))
        progress(db, status="processing", total=2)
        append(db, "forms", form)
        first = (await client.get(url)).json()
        assert first["cursor"] == 1 and first["base"] == base
        assert first["forms"] == [form] and not first["guideReviews"]
        assert first["project"]["done"] == 1 and first["project"]["forms"] == 1
        append(db, "guides", guide)
        progress(db, status="complete")
    second = (await client.get(url + "?after=1")).json()
    assert second["cursor"] == 2 and "base" not in second
    assert second["guideReviews"] == [guide] and not second["forms"]
    assert second["project"]["done"] == 2 and second["project"]["guides"] == 1
    final = (await client.get(url + "?after=2")).json()
    assert final["cursor"] == 2 and not final["forms"] and not final["guideReviews"]
    assert (await client.get(url)).json()["forms"] == [form]
    assert (await client.get(url + pages)).json()["text"] == "From project one"
    assert (await client.get(url + original)).content == PDF
    assert (await client.get(other + pages)).status_code == 404
    assert (await client.get(other + original)).status_code == 404
    assert (await client.get(other)).json()["cursor"] == 0


async def test_original_requires_eligibility_and_hash_and_respects_redaction(api):
    client, root, _ = api
    url = await create(client)
    doc = (await put(client, url)).json()["id"]
    folder = root / url.split("/")[-1]
    route = f"{url}/documents/{doc}"
    with connect(folder) as db:
        db.execute("INSERT INTO pages(doc,page,text) VALUES(?,1,'<redacted>')", (doc,))
        for eligible, restricted, code in (
            (False, False, 404),
            (False, True, 404),
            (True, True, 200),
            (True, False, 409),
        ):
            if code == 409:
                (folder / (doc + ".pdf")).write_bytes(b"changed")
            with db:
                db.execute(
                    "UPDATE files SET meta=?",
                    (encode(dict(eligible=eligible, restricted=restricted)),),
                )
            row = (await client.get(url + "/files")).json()["files"][0]
            assert (row["eligible"], row["restricted"]) == (eligible, restricted)
            response = await client.get(route + "/pdf")
            assert response.status_code == code
            library = await client.get(f"{url}/files/{doc}")
            if not eligible and not restricted:
                assert (
                    library.content == PDF
                    and "Review.PDF" in library.headers["content-disposition"]
                )
            else:
                assert library.status_code == code
            if restricted and eligible:
                assert "&lt;redacted&gt;" in response.text and PDF not in response.content
                assert library.content == response.content
            if not eligible:
                assert (await client.get(route + "/pages/1")).status_code == 404


async def test_restart_distinguishes_running_projects_from_interrupted_jobs(api):
    client, root, _ = api
    url = await create(client)
    folder = root / url.split("/")[-1]
    with connect(folder) as db:
        progress(db, status="processing")
    with worker_lock(folder) as held:
        assert held
        projects.router(root, root.parent, launch=lambda p: None)
        assert (await client.get(url)).json()["project"]["status"] == "processing"
    projects.router(root, root.parent, launch=lambda p: None)
    assert (await client.get(url)).json()["project"]["status"] == "failed"

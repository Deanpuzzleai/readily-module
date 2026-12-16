"""Exercise both review workflows with generated PDFs and no external services."""

import json
from io import BytesIO

import httpx
import pytest
from fastapi import FastAPI
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from readily.app import application
from readily.project_worker import run
from readily.projects import router


def pdf(*pages):
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(width=760, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        content = DecodedStreamObject()
        commands = ["BT /F1 12 Tf 32 750 Td 18 TL"]
        for line in lines:
            commands.append("<" + line.encode().hex() + "> Tj T*")
        content.set_data(("\n".join(commands) + "\nET").encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
async def client(tmp_path):
    app = FastAPI()
    app.include_router(
        router(tmp_path / "projects", tmp_path, launch=lambda path: run(path, tmp_path))
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as api:
        yield api


async def submit(client, uploads):
    created = await client.post("/api/projects", json={"name": "Local review"})
    url = "/api/projects/" + created.json()["id"]
    for i, (role, raw) in enumerate(uploads):
        result = await client.put(
            url + "/files",
            params={"role": role, "name": f"Item {i}.pdf"},
            content=raw,
            headers={"Content-Type": "application/pdf"},
        )
        assert result.status_code == 201
    assert (await client.post(url + "/start")).status_code == 202
    return url


@pytest.mark.anyio
async def test_local_app_starts_with_no_projects_and_serves_the_workspace(tmp_path):
    dist = tmp_path / "web/dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text('<div id="root"></div>')
    (dist / "mark.svg").write_text("<svg/>")
    app = application(tmp_path / "projects", dist)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        assert 'id="root"' in (await client.get("/")).text
        assert (await client.get("/mark.svg")).text == "<svg/>"
        assert (
            await client.get("/api/projects", headers={"host": "untrusted.test"})
        ).status_code == 400
        assert (await client.get("/api/projects")).json() == {"projects": []}


POLICY = [
    "Policy: AA.1000",
    "Title: Appeals",
    "Staff shall record each appeal within five working days.",
]


@pytest.mark.anyio
async def test_fresh_upload_streams_one_row_per_message_and_uses_only_project_documents(client):
    url = await submit(
        client,
        [
            (
                "policy",
                pdf(POLICY, ["Appeal deadlines are extended only if records are unavailable."]),
            ),
            (
                "form",
                pdf(
                    [
                        "1. Does the plan record each appeal?",
                        "2. How are appeal deadlines extended?",
                    ]
                ),
            ),
            ("guide", pdf(["Plans must record appeals within five working days."])),
            ("apl", pdf(["All Plan Letter 10-099", "Plans must document appeal deadlines."])),
        ],
    )
    done = (await client.get(url)).json()
    state = done["project"]
    assert state["status"] == "complete" and state["mode"] == "Local search"
    assert state["forms"] == 2 and state["guides"] == 2
    assert done["base"]["guide"]["pages"] == 2
    blocks = done["base"]["guide"]["ledger"]
    assert {b["page"] for b in blocks} == {1, 2}
    assert {b["source_page"] for b in blocks} == {1}
    events = await client.get(url + "/events")
    updates = [
        json.loads(line[6:]) for line in events.text.splitlines() if line.startswith("data: ")
    ]
    assert [u["cursor"] for u in updates] == [1, 2, 3, 4]
    assert all(len(u["forms"]) + len(u["guideReviews"]) == 1 for u in updates)
    assert ["base" in u for u in updates] == [True, False, False, False]
    assert (
        sum(
            s.startswith("data: ")
            for s in (await client.get(url + "/events?after=2")).text.splitlines()
        )
        == 2
    )
    assert done["forms"][0]["evidence"]
    for item in done["forms"] + done["guideReviews"]:
        assert "decision" not in item and "finding" not in item
        for e in item["source"] + item["evidence"]:
            response = await client.get(f"{url}/documents/{e['document']}/pages/{e['page']}")
            assert response.json()["text"][e["start"] : e["end"]] == e["quote"]
    hits = (await client.post(url + "/search", json={"q": "appeal"})).json()["hits"]
    assert hits and all(e["code"] == "AA.1000" for e in hits)


@pytest.mark.anyio
async def test_an_apl_referenced_by_the_form_is_linked_without_creating_duplicate_items(client):
    url = await submit(
        client,
        [
            ("policy", pdf(POLICY)),
            ("apl", pdf(["ALL PLAN LETTER 10-012", "Plans must log appeals."])),
            ("form", pdf(["1. Do staff log appeals?", "(Reference: APL 10-012, page 1)"])),
        ],
    )
    result = (await client.get(url)).json()
    assert result["project"]["status"] == "complete"
    assert not result["guideReviews"]
    assert [r["code"] for r in result["forms"][0]["source"]] == ["Item 2", "APL 10-012"]


@pytest.mark.anyio
async def test_unreadable_pdf_fails_visibly_and_empty_narrative_keeps_ledger(client):
    failed = await submit(
        client, [("policy", pdf([])), ("guide", pdf(["Plans must log appeals."]))]
    )
    state = (await client.get(failed)).json()["project"]
    assert state["status"] == "failed" and "selectable text" in state["error"]
    empty = await submit(
        client, [("policy", pdf(POLICY)), ("guide", pdf(["This is background only."]))]
    )
    result = (await client.get(empty)).json()
    assert result["project"]["status"] == "complete" and not result["guideReviews"]
    assert result["base"]["guide"]["ledger"][0]["disposition"] == "context"

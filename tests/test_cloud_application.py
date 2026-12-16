"""Hosted routing uses the project workspace and the built frontend only."""

from secrets import token_urlsafe
from types import SimpleNamespace

import httpx
import pytest

from readily import cloud_app, gate

pytestmark = pytest.mark.anyio


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    dist = tmp_path / "web/dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text('<div id="root"></div><script src="/assets/main.js"></script>')
    (dist / "mark.svg").write_text("<svg/>")
    (dist / "assets/main.js").write_text("void 0")
    (dist / "assets/type.woff2").write_bytes(b"font")
    store = SimpleNamespace(list_projects=lambda: [], ai_remaining=lambda: None)
    monkeypatch.setattr(cloud_app, "clients", lambda: store)
    monkeypatch.setenv("READILY_ACCESS", "private")
    monkeypatch.setenv("READILY_DATABASE", "readily")
    monkeypatch.setenv("K_SERVICE", "readily")
    return store


def client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=cloud_app.application()),
        base_url="https://workspace.test",
    )


async def test_private_project_routes_and_spa(workspace):
    async with client() as session:
        home = await session.get("/#project/" + "a" * 32 + "/form/1")
        assert home.status_code == 200 and 'id="root"' in home.text
        js = await session.get("/assets/main.js")
        assert js.headers["content-type"].startswith("text/javascript")
        assert (await session.get("/assets/type.woff2")).headers["content-type"] == "font/woff2"
        listing = await session.get("/api/projects")
        data = listing.json()
        assert data["cloud"] and not data["shared"] and data["projects"] == []
        for path in ("/health", "/healthz"):
            assert (await session.get(path)).json() == {"status": "ok"}
        for response in (home, js, listing):
            assert response.headers["cache-control"] == "private, no-store"
            assert response.headers["referrer-policy"] == "no-referrer"
            assert response.headers["x-content-type-options"] == "nosniff"
            assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        for path in ("/docs", "/openapi.json"):
            assert (await session.get(path)).status_code == 404


async def test_shared_gate_also_covers_assets_and_health(workspace, monkeypatch):
    monkeypatch.setenv("READILY_ACCESS", "shared")
    monkeypatch.setenv("READILY_DATABASE", "readily-shared")
    monkeypatch.setenv("K_SERVICE", "readily-shared")
    monkeypatch.setenv("READILY_GATE", gate.make_secret(token_urlsafe(24)))
    async with client() as session:
        assert 'name="password"' in (await session.get("/")).text
        assert (await session.get("/mark.svg")).text == "<svg/>"
        for path in ("/api/projects", "/health", "/healthz", "/assets/main.js"):
            assert (await session.get(path)).status_code == 401

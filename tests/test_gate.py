"""Exercise the HTTPS gate in-process with ephemeral credentials and a fake transaction."""

import re
from secrets import token_urlsafe
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from readily import cloud_store, gate

pytestmark = pytest.mark.anyio
ORIGIN = "https://workspace.test"
LOGIN = "/auth/login"
LOGOUT = "/auth/logout"


class Attempts:
    record = None
    writes = 0

    def collection(self, name):
        assert name == "gate"
        return self

    def document(self, name):
        assert name == "attempts"
        return self

    def get(self, transaction):
        assert transaction is self
        return SimpleNamespace(to_dict=lambda: self.record)

    def set(self, ref, data):
        assert ref is self
        self.writes += 1
        self.record = data


@pytest.fixture(scope="module")
def credentials():
    password = token_urlsafe(24)
    return password, gate.make_secret(password)


def _client(db, secret):
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    def private(path: str):
        return {"served": path}

    gate.protect(app, SimpleNamespace(db=db), secret)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers={"Origin": ORIGIN},
        follow_redirects=False,
    )


@pytest.fixture
async def workspace(monkeypatch, credentials):
    monkeypatch.setattr(cloud_store, "transact", lambda db, fn: fn(db))
    password, secret = credentials
    db = Attempts()
    async with _client(db, secret) as client:
        yield client, password, db


def test_configuration_fails_closed():
    for invalid in (None, "", token_urlsafe(20)):
        with pytest.raises(RuntimeError):
            _client(Attempts(), invalid)
    with pytest.raises(ValueError):
        gate.make_secret("  ")


async def test_only_login_and_mark_available_before_authentication(workspace):
    client, _, db = workspace
    for path in ("/", LOGIN):
        response = await client.get(path)
        assert response.status_code == 200
        assert 'name="password"' in response.text and "__ERROR__" not in response.text
        nonce = re.search('nonce="([^"]+)"', response.text)[1]
        assert response.headers["content-security-policy"].count(f"'nonce-{nonce}'") == 2
        assert "no-store" in response.headers["cache-control"]
    assert (await client.get("/mark.svg")).json() == {"served": "mark.svg"}
    for method, path in (
        ("GET", "/assets/main.js"),
        ("GET", "/api/projects"),
        ("GET", "/api/projects/a/events"),
        ("GET", "/api/projects/a/documents/b/pdf"),
        ("PUT", "/api/projects/a/files"),
        ("POST", "/api/projects/a/search"),
        ("PUT", "/api/projects/a/drafts/form-1"),
        ("DELETE", "/api/projects/a"),
        ("POST", LOGOUT),
    ):
        assert (await client.request(method, path)).status_code == 401
    assert not db.writes


async def test_signed_session_expiry_rotation_and_logout(workspace, monkeypatch):
    client, password, db = workspace
    response = await client.post(LOGIN, data={"password": password})
    assert response.status_code == 303 and response.headers["location"] == "/"
    cookie = response.headers["set-cookie"]
    assert all(
        t in cookie
        for t in ("__Host-", "Secure", "HttpOnly", "Path=/", "Max-Age=28800", "SameSite=strict")
    )
    assert "Domain=" not in cookie and password not in cookie
    assert db.record["slots"] == {}
    assert (await client.get("/api/projects")).json() == {"served": "api/projects"}
    assert (await client.post("/api/projects/a/search")).status_code == 200
    token = client.cookies[gate._COOKIE]
    forged = token[:-1] + ("1" if token[-1] == "0" else "0")
    header = {"cookie": f"{gate._COOKIE}={forged}"}
    assert (await client.get("/api/projects", headers=header)).status_code == 401
    async with _client(db, gate.make_secret(password)) as other:
        other.cookies.update(client.cookies)
        assert (await other.get("/api/projects")).status_code == 401
    with monkeypatch.context() as clock:
        clock.setattr(gate, "time", lambda: int(token[:10]) + 8 * 3600)
        assert (await client.get("/api/projects")).status_code == 401
    assert (await client.post(LOGOUT)).status_code == 303
    assert not client.cookies and (await client.get("/api/projects")).status_code == 401


async def test_reject_foreign_mutations_and_invalid_input_without_verifying(workspace):
    client, password, db = workspace
    for headers in (
        {"origin": "null"},
        {"origin": "https://different.test"},
        {"sec-fetch-site": "cross-site"},
    ):
        for path in (LOGIN, LOGOUT, "/api/projects"):
            assert (
                await client.post(path, data={"password": password}, headers=headers)
            ).status_code == 403
    assert (await client.post(LOGIN, json={"password": password})).status_code == 400
    for value in (password * 40, "", [password, password]):
        assert (await client.post(LOGIN, data={"password": value})).status_code == 400
    del client.headers["origin"]
    assert (await client.post(LOGIN, data={"password": password})).status_code == 403
    assert not db.writes


async def test_failure_window_is_shared_and_rejects_login_if_store_unavailable(
    workspace, credentials, monkeypatch
):
    client, password, db = workspace
    monkeypatch.setattr(gate, "_ATTEMPTS", 2)
    now = gate.time()
    for index in range(2):
        wrong = token_urlsafe(24)
        response = await client.post(
            LOGIN, data={"password": wrong}, headers={"X-Forwarded-For": f"192.0.2.{index}"}
        )
        assert (
            response.status_code == 401
            and wrong not in response.text
            and wrong not in str(db.record)
        )
    async with _client(db, credentials[1]) as other:
        blocked = await other.post(LOGIN, data={"password": password})
        assert blocked.status_code == 429 and not other.cookies
        assert int(blocked.headers["retry-after"]) == gate._WINDOW
    monkeypatch.setattr(gate, "time", lambda: now + gate._WINDOW + 5)
    assert (await client.post(LOGIN, data={"password": password})).status_code == 303
    client.cookies.clear()

    def offline(*args):
        raise OSError

    monkeypatch.setattr(cloud_store, "transact", offline)
    assert (await client.post(LOGIN, data={"password": password})).status_code == 503
    assert not client.cookies

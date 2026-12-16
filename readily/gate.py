"""Single shared workspace password for the isolated HTTPS demo deployment."""

import re
from base64 import b64decode, urlsafe_b64encode
from hashlib import scrypt
from hmac import compare_digest, digest
from html import escape
from pathlib import Path
from secrets import token_bytes, token_hex, token_urlsafe
from threading import Lock
from time import time
from urllib.parse import parse_qsl

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from . import cloud_store

_COOKIE = "__Host-readily"
_LIFETIME = 8 * 3600
_WINDOW = 60
_ATTEMPTS = 8
_MEMORY = Lock()


def _derive(password, salt):
    # Bound concurrent memory use inside each process. The transaction limits all instances.
    with _MEMORY:
        return scrypt(password, salt=salt, n=2**17, r=8, p=1, dklen=32, maxmem=192 * 1024**2)


def make_secret(password: str) -> str:
    """Generate one opaque configuration for Secret Manager. Rotation invalidates sessions."""
    raw = password.encode("utf-8")
    if not password.strip() or len(raw) > 256:
        raise ValueError("Use a nonblank password of at most 256 UTF-8 bytes.")
    salt = token_bytes(16)
    return urlsafe_b64encode(b"\x01" + salt + _derive(raw, salt) + token_bytes(32)).decode()


def _config(secret):
    try:
        config = b64decode(secret, altchars=b"-_", validate=True)
    except (TypeError, ValueError):
        config = b""
    if len(config) != 81 or config[0] != 1:
        raise RuntimeError("The workspace gate is not configured.")
    return config[1:17], config[17:49], config[49:]


def _signed(key, message):
    return message + "." + digest(key, message.encode(), "sha256").hex()


def _valid(key, token):
    if not re.fullmatch(r"[0-9]{10}\.[a-f0-9]{32}\.[a-f0-9]{64}", token):
        return False
    message = token.rsplit(".", 1)[0]
    return (
        compare_digest(token, _signed(key, message)) and 0 <= time() - int(token[:10]) < _LIFETIME
    )


def _verify(db, raw, salt, expected):
    """Reserve a slot before expensive work, then release only a successful attempt."""
    ref = db.collection("gate").document("attempts")
    slot = token_hex(16)

    def update(tx, *, release=False):
        now = time()
        previous = ref.get(transaction=tx).to_dict() or {}
        active = {
            k: stamp for k, stamp in previous.get("slots", {}).items() if stamp > now - _WINDOW
        }
        if release:
            active.pop(slot, None)
        elif len(active) >= _ATTEMPTS:
            return False
        else:
            active[slot] = now
        tx.set(ref, {"slots": active})
        return True

    if not cloud_store.transact(db, update):
        return 429
    if not compare_digest(_derive(raw, salt), expected):
        return 401
    cloud_store.transact(db, lambda tx: update(tx, release=True))
    return 200


async def _password(request):
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media != "application/x-www-form-urlencoded":
        return None
    body = bytearray()
    try:
        async for part in request.stream():
            if len(body) + len(part) > 1024:
                return None
            body.extend(part)
        [(name, value)] = parse_qsl(
            body.decode("ascii"), strict_parsing=True, errors="strict", max_num_fields=1
        )
        raw = value.encode("utf-8")
        return raw if name == "password" and 0 < len(raw) <= 256 else None
    except (ValueError, ClientDisconnect):
        return None


def protect(app, store: cloud_store.Workspace, secret: str):
    """Install after the cloud routes. All paths are private unless explicitly allowed."""
    salt, expected, key = _config(secret)
    template = Path(__file__).with_name("login.html").read_text(encoding="utf-8")

    def login(status=200, error=""):
        nonce = token_urlsafe(24)
        html = template.replace("__NONCE__", nonce).replace("__ERROR__", escape(error))
        csp = (
            f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
            "img-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        )
        response = HTMLResponse(html, status_code=status, headers={"Content-Security-Policy": csp})
        if status == 429:
            response.headers["Retry-After"] = str(_WINDOW)
        return response

    async def dispatch(request, call_next):
        method, path = request.method, request.scope["path"]
        if method not in {"GET", "HEAD"}:
            # TLS terminates at Cloud Run. Never accept a missing, null or foreign Origin.
            host = request.headers.get("host")
            if (
                not host
                or request.headers.getlist("origin") != ["https://" + host]
                or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            ):
                return JSONResponse({"detail": "Same-origin request required."}, status_code=403)
        if path in {"/mark.svg", "/readily.png"} and method in {"GET", "HEAD"}:
            return await call_next(request)
        if path == "/auth/login" and method == "POST":
            raw = await _password(request)
            if not raw:
                return login(400, "Enter a valid workspace password.")
            try:
                result = await run_in_threadpool(_verify, store.db, raw, salt, expected)
            except Exception:
                return login(503, "Sign-in is temporarily unavailable. Try again later.")
            if result == 429:
                return login(429, "Too many attempts. Wait a minute and try again.")
            if result != 200:
                return login(401, "Check the workspace password and try again.")
            response = RedirectResponse("/", 303)
            token = _signed(key, f"{int(time())}.{token_hex(16)}")
            response.set_cookie(
                _COOKIE, token, max_age=_LIFETIME, secure=True, httponly=True, samesite="strict"
            )
            return response
        if not _valid(key, request.cookies.get(_COOKIE, "")):
            if path in {"/", "/auth/login"} and method == "GET":
                return login()
            return JSONResponse({"detail": "Sign in to the workspace."}, status_code=401)
        if path == "/auth/logout" and method == "POST":
            response = RedirectResponse("/", 303)
            response.delete_cookie(_COOKIE, secure=True, httponly=True, samesite="strict")
            return response
        if path == "/auth/login" and method == "GET":
            return RedirectResponse("/", 303)
        return await call_next(request)

    @app.middleware("http")
    async def gate(request: Request, call_next):
        response = await dispatch(request, call_next)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    return app

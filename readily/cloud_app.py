"""Cloud Run service for one IAM-only or password-gated workspace."""

import asyncio
import json
import math
import os
import re
from datetime import datetime
from urllib.parse import unquote

import uvicorn
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .cloud_store import OPENAI_MIN_USD, clients, uncapped_ai
from .privacy import has_credentials
from .project_index import manual, related
from .project_store import connect, read_page
from .projects import (
    body_text,
    check_origin,
    json_body,
    pdf_response,
    related_request,
    validate_upload,
    workspace,
)
from .reuse import duplicate_review
from .sources import encode


def launch(key):
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    url = "https://run.googleapis.com/v2/" + os.environ["READILY_JOB"] + ":run"
    overrides = [{"env": [{"name": "READILY_PROJECT_ID", "value": key}]}]
    with AuthorizedSession(credentials) as session:
        response = session.post(
            url, json={"overrides": {"containerOverrides": overrides}}, timeout=20
        )
        response.raise_for_status()


def cloud_origin(request: Request):
    # The authenticated gcloud proxy changes Host. Only trust its configured loopback port.
    port = os.getenv("READILY_PROXY_PORT")
    # Cloud Run terminates TLS before forwarding HTTP to the container.
    if (
        request.headers.get("x-forwarded-proto") == "https"
        and request.headers.get("origin") == "https://" + request.headers.get("host", "")
        and request.headers.get("sec-fetch-site", "same-origin") == "same-origin"
    ):
        return
    if port and request.headers.get("origin") in (
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
    ):
        if request.headers.get("sec-fetch-site", "same-origin") == "same-origin":
            return
    check_origin(request)


async def read_limited(request, size):
    raw = bytearray()
    async for part in request.stream():
        if len(raw) + len(part) > size:
            raise HTTPException(413, "Request exceeds the size limit.")
        raw.extend(part)
    return bytes(raw)


def validate_draft(data, name):
    try:
        body = json.loads(data)
        rev, raw = body["revision"], body["raw"]
        if type(rev) is not int or rev < 0 or not isinstance(raw, str) or len(raw.encode()) > 65536:
            raise ValueError
        if not name.startswith("block-"):
            value = json.loads(raw)
            options = (
                ("Yes", "Partial", "No")
                if name.startswith("form-")
                else ("Covered", "Update policy", "Write new policy")
            )
            if (
                value["decision"] not in ("", "Needs review", *options)
                or not isinstance(value["note"], str)
                or not isinstance(value["selected"], list)
                or not isinstance(value["updated"], str)
                or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", value["updated"])
            ):
                raise ValueError
            datetime.fromisoformat(value["updated"])
            seen = set()
            for choice in value["selected"]:
                if isinstance(choice, str):
                    identity = choice
                else:
                    if choice["role"] != "lead" or "quote" in choice:
                        raise ValueError
                    identity = ".".join(
                        str(choice[k]) for k in ("document", "page", "start", "end")
                    )
                    if identity != choice["id"]:
                        raise ValueError
                if (
                    not re.fullmatch(r"[0-9a-f]{16}\.[1-9]\d*\.\d+\.\d+", identity)
                    or identity in seen
                ):
                    raise ValueError
                seen.add(identity)
        return rev, raw
    except (TypeError, ValueError, KeyError, RecursionError):
        raise HTTPException(400, "Invalid draft.") from None


def router(store, submit=launch):
    api = APIRouter(prefix="/api/projects", dependencies=[Depends(cloud_origin)])

    shared = os.getenv("READILY_ACCESS") == "shared"
    limit = float(os.getenv("READILY_AI_LIMIT", "0"))
    if not math.isfinite(limit) or limit < 0:
        limit = 0
    uncapped = uncapped_ai()
    openai_available = os.getenv("READILY_OPENAI") == "1" and (uncapped or limit > 0)

    @api.get("")
    def listing():
        remaining = store.ai_remaining() if not uncapped and limit > 0 else None
        return {
            "projects": store.list_projects(),
            "cloud": True,
            "shared": shared,
            "aiUncapped": uncapped,
            **({} if uncapped else {"aiLimit": limit}),
            "openaiAvailable": openai_available,
            **({"aiRemaining": remaining} if remaining is not None else {}),
        }

    @api.post("", status_code=201)
    async def create(request: Request, assisted: bool = False, openai: bool = False):
        if openai and not (assisted and openai_available):
            raise HTTPException(400, "OpenAI requires AI assistance and an enabled workspace.")
        if assisted and not uncapped:
            remaining = await run_in_threadpool(store.ai_remaining)
            if remaining is None or min(remaining, limit) < (OPENAI_MIN_USD if openai else 0.01):
                raise HTTPException(409, "AI assistance is unavailable. Try again later.")
        return await run_in_threadpool(
            store.create, await body_text(request, "name", 1, 100), assisted, openai
        )

    @api.get("/{key}/files")
    def files(key: str):
        return {"files": store.files(key)}

    @api.get("/{key}/files/{doc}")
    def original(key: str, doc: str):
        with store.index(key) as folder, connect(folder) as db:
            return pdf_response(db, doc, lambda: store.pdf(key, doc), library=True)

    @api.put("/{key}/files", status_code=201)
    async def upload(key: str, role: str, request: Request):
        name = unquote(request.headers.get("x-readily-file", ""))
        validate_upload(role, name, request)
        upload_id = request.headers.get("x-readily-upload")
        if upload_id is not None and not re.fullmatch(r"[a-f0-9]{32}", upload_id):
            raise HTTPException(400, "Invalid upload identifier.")
        raw = await read_limited(request, 30 * 1024**2)
        if b"%PDF-" not in raw[:1024]:
            raise HTTPException(400, "The file does not contain a PDF header.")
        return await run_in_threadpool(store.add_file, key, role, name, raw, upload_id)

    @api.delete("/{key}", status_code=204)
    def discard(key: str):
        store.discard(key)

    @api.delete("/{key}/permanent", status_code=204)
    def delete_project(key: str):
        store.delete_project(key)

    @api.post("/{key}/start", status_code=202)
    def start(key: str, fresh: bool = False):
        if not fresh and (duplicate := duplicate_review(store, key)):
            raise HTTPException(409, detail={"duplicate": duplicate})
        state, queued = store.transition(
            key, "uploading", "queued", "Queued", "Starting the document processor."
        )
        if queued:
            try:
                submit(key)
            except Exception:
                # A timeout can arrive after the worker has successfully claimed the project.
                state, _ = store.transition(
                    key,
                    "queued",
                    "failed",
                    "Could not start review",
                    "The processor was unavailable. Start a new project to retry.",
                )
        return state

    def change(key, action):
        state, resume = store.control(key, action)
        if resume:
            try:
                submit(key)
            except Exception:
                # A lost response can arrive after the new job has claimed the queue.
                state = store.finish_stop(key, launch_failed=True)
                if state["status"] == "paused":
                    raise HTTPException(503, "Could not resume analysis. Try again.") from None
        return state

    @api.post("/{key}/pause")
    def pause(key: str):
        return change(key, "pause")

    @api.post("/{key}/resume")
    def resume(key: str):
        return change(key, "resume")

    @api.post("/{key}/cancel")
    def cancel(key: str):
        return change(key, "cancel")

    @api.get("/{key}")
    def get(key: str, after: int = 0):
        return store.changes(key, after)

    @api.get("/{key}/events")
    async def events(key: str, after: int = 0):
        value = await run_in_threadpool(store.changes, key, after)

        async def stream():
            cursor, last, idle = after, None, 0
            current = value
            while True:
                state = current["project"]
                if cursor != current["cursor"] or last != state:
                    yield "data: " + encode(current) + "\n\n"
                    cursor, last, idle = current["cursor"], state, 0
                if cursor == state["forms"] + state["guides"]:
                    if state["status"] in {"failed", "complete", "paused", "cancelled"}:
                        return
                    idle += 1
                    if idle % 10 == 0:
                        yield ": alive\n\n"
                    await asyncio.sleep(1)
                try:
                    current = await run_in_threadpool(store.changes, key, cursor)
                except HTTPException as exc:
                    if exc.status_code == 404:
                        return
                    raise

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @api.get("/{key}/documents/{doc}/pages/{n}")
    def page(key: str, doc: str, n: int):
        with store.index(key) as folder, connect(folder) as db:
            item = read_page(db, doc, n) if 1 <= n < 2**31 else None
            if not item:
                raise HTTPException(404, "Page unavailable.")
            return {**item, "snapshot": key}

    @api.get("/{key}/documents/{doc}/pdf")
    def pdf(key: str, doc: str):
        with store.index(key) as folder, connect(folder) as db:
            return pdf_response(db, doc, lambda: store.pdf(key, doc))

    @api.post("/{key}/search")
    async def search(key: str, request: Request):
        q = await body_text(request, "q", 2, 300)

        def lookup():
            with store.index(key) as folder:
                return {"hits": manual(folder, q)}

        return await run_in_threadpool(lookup)

    @api.post("/{key}/related")
    async def alternatives(key: str, request: Request):
        args = await related_request(request)

        def lookup():
            with store.index(key) as folder:
                return {"hits": related(folder, *args)}

        return await run_in_threadpool(lookup)

    @api.get("/{key}/drafts")
    def drafts(key: str):
        return store.drafts(key)

    @api.put("/{key}/drafts/{name}")
    async def save(key: str, name: str, request: Request):
        if request.headers.get("content-type", "").partition(";")[0] != "application/json":
            raise HTTPException(415, "Expected JSON.")
        revision, raw = validate_draft(await read_limited(request, 150_000), name)
        return await run_in_threadpool(store.save, key, name, revision, raw)

    @api.post("/{key}/obligations")
    async def promote(key: str, request: Request):
        body = await json_body(request, 24576)
        block, text = body.get("block"), body.get("text")
        if (
            type(block) is not int
            or not 0 <= block < 10_000_000
            or not isinstance(text, str)
            or not 1 <= len(text.strip()) <= 4000
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", text)
            or has_credentials(text)
        ):
            raise HTTPException(400, "Choose a source block and enter up to 4,000 characters.")
        return await run_in_threadpool(store.promote, key, block, text.strip())

    # Do not include potentially large diagnostic records in the queue or
    # register a diagnostics endpoint on the shared deployment.
    if not shared:

        @api.get("/{key}/traces/{kind}/{number}")
        def trace(key: str, kind: str, number: int):
            return store.trace(key, kind, number)

    return api


def application():
    from .gate import protect

    store = clients()
    app = workspace(router(store), "web/dist")
    mode = os.getenv("READILY_ACCESS")
    if mode == "shared" and os.environ["READILY_DATABASE"] == "readily-shared":
        return protect(app, store, os.environ["READILY_GATE"])
    if (
        mode == "private"
        and os.environ["READILY_DATABASE"] == "readily"
        and os.environ.get("K_SERVICE") == "readily"
    ):
        return app
    raise RuntimeError("Unknown service access configuration")


if __name__ == "__main__":
    uvicorn.run(
        application(),
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
    )

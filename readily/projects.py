"""Single-user project API. A worker process reads PDFs outside the request loop."""

import asyncio
import json
import mimetypes
import re
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from pathlib import Path
from threading import Lock
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .privacy import has_credentials
from .project_store import (
    SCHEMA,
    changes,
    connect,
    inventory,
    read_page,
    status,
    update,
    worker_lock,
)
from .sources import encode

MAX_FILE = 50 * 1024**2
MAX_PROJECT = 2 * 1024**3
MAX_FILES = 1000
DELETABLE_STATES = {"paused", "cancelled", "complete", "failed", "deleting"}


def check_origin(request: Request):
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site" or (
        origin and origin != str(request.base_url).rstrip("/")
    ):
        raise HTTPException(403, "Open this project in Readily.")


async def json_body(request, limit=4096):
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "Expected JSON.")
    raw = bytearray()
    async for piece in request.stream():
        if len(raw) + len(piece) > limit:
            raise HTTPException(413, "Request too large.")
        raw.extend(piece)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except (ValueError, RecursionError):
        pass
    raise HTTPException(400, "Expected a JSON object.")


async def related_request(request):
    obj = await json_body(request, 32768)
    q, ids = obj.get("q"), obj.get("exclude")
    if (
        not isinstance(q, str)
        or not q.strip()
        or len(q) > 4000
        or re.search(r"[\ud800-\udfff]", q)
        or has_credentials(q)
        or not isinstance(ids, list)
        or len(ids) > 50
        or not all(
            isinstance(i, str) and re.fullmatch(r"[a-f0-9]{16}\.\d{1,10}\.\d{1,10}\.\d{1,10}", i)
            for i in ids
        )
    ):
        raise HTTPException(400, "Invalid related page request.")
    return q, ids


async def body_text(request, field, low, high):
    try:
        value = (await json_body(request)).get(field)
        if (
            isinstance(value, str)
            and low <= len(value.strip()) <= high
            and not has_credentials(value)
            and not re.search(r"[\x00-\x1f\ud800-\udfff]", value)
        ):
            return value.strip()
    except (ValueError, RecursionError):
        pass
    raise HTTPException(400, f"Enter a valid {field} of {low}–{high} characters.")


def initial_state(key, name):
    return dict(
        id=key,
        name=name,
        status="uploading",
        stage="Uploading PDFs",
        detail="Waiting for PDFs.",
        done=0,
        total=0,
        forms=0,
        guides=0,
        documents=0,
        created=datetime.now(timezone.utc).isoformat(),
        warnings=[],
        mode="Local search",
    )


def stop_changes(state):
    """Finalize a requested stop only when no worker can still publish results."""
    if state["status"] == "cancelling":
        return dict(
            status="cancelled",
            stage="Cancelled",
            detail="Analysis cancelled. Completed items are still available.",
            canResume=False,
            resumeNote=None,
        )
    if state["status"] != "pausing":
        return {}
    prepared = state.get("checkpoint", False)
    resumable = prepared or not (state["forms"] or state["guides"])
    note = None
    if not resumable:
        note = "This analysis has no saved checkpoint. Start a new project to run it again."
    elif not prepared:
        note = "Resuming will restart document preparation using the uploaded files."
    return dict(
        status="paused",
        stage="Paused",
        detail="Analysis paused. Completed items are still available.",
        canResume=resumable,
        resumeNote=note,
    )


def control_changes(state, action):
    """Shared transitions for local and hosted projects, applied inside a transaction."""
    current = state["status"]
    if action == "resume":
        if current in {"queued", "processing"}:
            return {}
        if current == "paused" and state.get("canResume"):
            return dict(
                status="queued",
                stage="Queued",
                detail="Waiting to resume analysis.",
                canResume=False,
                resumeNote=None,
            )
    elif action == "pause":
        if current in {"paused", "pausing"}:
            return {}
        if current == "queued":
            return stop_changes(dict(state, status="pausing"))
        if current == "processing":
            return dict(status="pausing", stage="Pausing", detail="Finishing work in progress.")
    elif action == "cancel":
        if current in {"cancelled", "cancelling"}:
            return {}
        if current in {"queued", "paused"}:
            return stop_changes(dict(state, status="cancelling"))
        if current in {"processing", "pausing"}:
            return dict(status="cancelling", stage="Cancelling", detail="Stopping analysis.")
    raise HTTPException(409, "This action is unavailable for the current analysis state.")


def local_control(db, interrupted):
    if status(db)["status"] in {"pausing", "cancelling"}:
        raise interrupted()


def stopped(db, *, interrupted=()):
    # A cancel may supersede a pause while the worker finishes its current unit.
    with db:
        db.execute("BEGIN IMMEDIATE")
        state = status(db)
        if changeset := stop_changes(state):
            update(db, **changeset)
        elif state["status"] in interrupted:
            update(
                db,
                status="failed",
                stage="Processing interrupted",
                error="Processing stopped before all items were ready. Completed items are available.",
            )


def validate_upload(role, name, request):
    if (
        role not in {"form", "guide", "policy", "apl"}
        or not name.lower().endswith(".pdf")
        or len(name) > 255
        or re.search(r"[\\/:\x00-\x1f]", name)
        or has_credentials(name)
        or request.headers.get("content-type", "").split(";")[0] != "application/pdf"
    ):
        raise HTTPException(400, "Choose a PDF and a valid document type.")


def pdf_response(db, doc, read_bytes, *, library=False):
    row = db.execute("SELECT name,sha,meta FROM files WHERE id=?", (doc,)).fetchone()
    if not row or not row["meta"]:
        raise HTTPException(404, "PDF unavailable.")
    meta = json.loads(row["meta"])
    # Out-of-scope policies can be inspected in Files, never cited. Their text is
    # not indexed, so there is no safe preview for restricted originals.
    if not meta["eligible"] and (not library or meta["restricted"]):
        raise HTTPException(404, "PDF unavailable.")
    if meta["restricted"]:
        sections = "".join(
            f'<section id="page={n}"><h2>Page {n}</h2><pre>{escape(text)}</pre></section>'
            for n, text in db.execute(
                "SELECT page,text FROM pages WHERE doc=? ORDER BY page", (doc,)
            )
        )
        return HTMLResponse(
            "<p>Redacted source text. Original PDF withheld due to a sensitive link.</p>" + sections
        )
    raw = read_bytes()
    if sha256(raw).hexdigest() != row["sha"]:
        raise HTTPException(409, "The PDF changed after processing.")
    return Response(
        raw,
        media_type="application/pdf",
        headers={"Content-Disposition": "inline; filename*=UTF-8''" + quote(row["name"], safe="")},
    )


def run_worker(folder, source_root):
    # A queued project can be cancelled and deleted before the executor wakes.
    if not (folder / "project.sqlite").is_file():
        return
    try:
        args = [
            sys.executable,
            *(["-s"] if sys.flags.no_user_site else []),
            "-m",
            "readily.project_worker",
            str(folder),
            str(source_root),
        ]
        result = subprocess.run(args, stdin=subprocess.DEVNULL, timeout=4 * 60 * 60)
        if result.returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        with connect(folder) as db:
            stopped(db, interrupted={"queued", "processing"})
    except FileNotFoundError:
        return


def router(root: Path, source_root: Path, *, launch=None):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    api = APIRouter(prefix="/api/projects", dependencies=[Depends(check_origin)])
    queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="project")
    lifecycle = Lock()

    def project_path(key):
        if re.fullmatch("[a-f0-9]{32}", key):
            path = root / key
            db = path / "project.sqlite"
            if (
                not path.is_symlink()
                and not path.is_junction()
                and path.resolve() == path
                and db.is_file()
                and not db.is_symlink()
                and db.stat().st_nlink == 1
            ):
                return path

    def directory(key):
        if path := project_path(key):
            return path
        raise HTTPException(404, "Project unavailable.")

    @contextmanager
    def read_project(key):
        with lifecycle:
            folder = directory(key)
            with connect(folder) as db:
                if status(db)["status"] == "deleting":
                    raise HTTPException(404, "Project unavailable.")
                yield folder, db

    def submit(folder):
        if launch is not None:
            launch(folder)
        else:
            queue.submit(run_worker, folder, source_root.resolve())

    def projects():
        for entry in root.glob("*/project.sqlite"):
            if folder := project_path(entry.parent.name):
                with connect(folder) as db:
                    state = status(db)
                if state["id"] == folder.name:
                    yield state

    # A queued job is claimed by exactly one worker using BEGIN IMMEDIATE.
    for p in projects():
        if p["status"] == "queued":
            submit(directory(p["id"]))
        elif p["status"] in {"processing", "pausing", "cancelling"}:
            folder = directory(p["id"])
            with worker_lock(folder) as acquired, connect(folder) as db:
                if acquired:
                    stopped(db, interrupted={"processing"})

    @api.get("")
    def listing():
        with lifecycle:
            active = [p for p in projects() if p["status"] != "uploading"]
        return {
            "projects": sorted(active, key=lambda p: p["created"], reverse=True),
        }

    @api.post("", status_code=201)
    async def create(request: Request):
        name = await body_text(request, "name", 1, 100)
        key = uuid4().hex
        folder = root / key
        folder.mkdir()
        state = initial_state(key, name)
        with connect(folder, create=True) as db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO state(payload) VALUES(?)", (encode(state),))
        return state

    @api.get("/{key}")
    def get(key: str, after: int = 0):
        if not 0 <= after <= 2**31 - 1:
            raise HTTPException(400, "Invalid cursor.")
        with read_project(key) as (_, db):
            return changes(db, after)

    @api.get("/{key}/events")
    def events(key: str, after: int = 0):
        if not 0 <= after <= 2**31 - 1:
            raise HTTPException(400, "Invalid cursor.")

        def next_update(cursor):
            with read_project(key) as (_, db):
                return changes(db, cursor, single=True)

        async def stream(value):
            cursor, last, idle = after, None, 0
            while True:
                state = value["project"]
                if cursor != value["cursor"] or last != state:
                    cursor, last, idle = value["cursor"], state, 0
                    yield "data: " + encode(value) + "\n\n"
                if cursor >= state["forms"] + state["guides"]:
                    if state["status"] in DELETABLE_STATES:
                        return
                    idle += 1
                    if idle % 125 == 0:
                        yield ": alive\n\n"
                    await asyncio.sleep(0.08)
                try:
                    value = await run_in_threadpool(next_update, cursor)
                except HTTPException as exc:
                    if exc.status_code == 404:
                        return  # Another tab deleted the project.
                    raise

        return StreamingResponse(
            stream(next_update(after)),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @api.get("/{key}/files")
    def files(key: str):
        with read_project(key) as (_, db):
            return {"files": inventory(db)}

    @api.get("/{key}/files/{doc}")
    def original(key: str, doc: str):
        with read_project(key) as (folder, db):
            return pdf_response(
                db, doc, lambda: (folder / (doc + ".pdf")).read_bytes(), library=True
            )

    @api.put("/{key}/files", status_code=201)
    async def upload(key: str, role: str, name: str, request: Request):
        folder = directory(key)
        validate_upload(role, name, request)
        with connect(folder) as db:
            if status(db)["status"] != "uploading":
                raise HTTPException(409, "The project is already submitted.")
        temp = folder / (uuid4().hex + ".part")
        digest = sha256()
        size = 0
        try:
            with temp.open("xb") as f:
                async for piece in request.stream():
                    size += len(piece)
                    if size > MAX_FILE:
                        raise HTTPException(413, "Each PDF must be at most 50 MiB.")
                    digest.update(piece)
                    f.write(piece)
            with temp.open("rb") as f:
                if b"%PDF-" not in f.read(1024):
                    raise HTTPException(400, "The file does not contain a PDF header.")
            checksum = digest.hexdigest()
            doc = checksum[:16] if role == "policy" else role + "_" + checksum[:16]
            with connect(folder) as db:
                db.execute("BEGIN IMMEDIATE")
                if status(db)["status"] != "uploading":
                    raise HTTPException(409, "The project is already submitted.")
                count, used = db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(size),0) FROM files"
                ).fetchone()
                if count >= MAX_FILES or used + size > MAX_PROJECT:
                    raise HTTPException(413, "Use up to 1,000 PDFs and 2 GiB per project.")
                if "uploaded_at" not in {r["name"] for r in db.execute("PRAGMA table_info(files)")}:
                    db.execute("ALTER TABLE files ADD COLUMN uploaded_at TEXT")
                try:
                    db.execute(
                        "INSERT INTO files(id,role,name,sha,size,uploaded_at) VALUES(?,?,?,?,?,?)",
                        (doc, role, name, checksum, size, datetime.now(timezone.utc).isoformat()),
                    )
                except sqlite3.IntegrityError:
                    raise HTTPException(
                        409, "An identical PDF already exists in this section."
                    ) from None
                temp.replace(folder / (doc + ".pdf"))
                update(db, documents=count + 1)
            return {"id": doc}
        finally:
            temp.unlink(missing_ok=True)

    @api.delete("/{key}", status_code=204)
    def discard(key: str):
        folder = directory(key)
        with connect(folder) as db:
            db.execute("BEGIN IMMEDIATE")
            if status(db)["status"] != "uploading":
                raise HTTPException(409, "Only an unsubmitted upload can be discarded.")
            update(db, status="discarded")
        for path in folder.iterdir():
            if re.fullmatch(
                r"(?:(?:form_|guide_|apl_)?[a-f0-9]{16}\.pdf|project\.sqlite(?:-wal|-shm)?)",
                path.name,
            ):
                path.unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()

    @api.delete("/{key}/permanent", status_code=204)
    def delete_project(key: str):
        with lifecycle:
            folder = directory(key)
            try:
                for path in folder.glob("*.sqlite*"):
                    if path.is_symlink() or path.is_junction() or path.stat().st_nlink > 1:
                        raise HTTPException(404, "Project unavailable.")
                with connect(folder) as db:
                    db.execute("BEGIN IMMEDIATE")
                    state = status(db)
                    if state["id"] != key:
                        raise HTTPException(404, "Project unavailable.")
                    if state["status"] not in DELETABLE_STATES:
                        raise HTTPException(409, "Pause or cancel the analysis before deleting.")
                    with worker_lock(folder) as acquired:
                        if not acquired:
                            raise HTTPException(
                                409, "The worker is still stopping. Try again shortly."
                            )
                        update(
                            db,
                            status="deleting",
                            stage="Deleting",
                            canResume=False,
                            detail="Deletion incomplete. Retry from Projects.",
                        )
                # Windows needs both SQLite handles closed. Keep the committed
                # state until last so a locked file leaves a retryable project.
                if folder.resolve(strict=True) != root / key:
                    raise HTTPException(404, "Project unavailable.")
                for path in folder.iterdir():
                    if path.name == "project.sqlite":
                        continue
                    if path.is_symlink() or not path.is_dir():
                        path.unlink(missing_ok=True)
                    elif path.is_junction():
                        path.rmdir()
                    elif path.resolve(strict=True) == path:
                        shutil.rmtree(path)
                    else:
                        raise HTTPException(503, "Could not verify the project directory.")
                (folder / "project.sqlite").unlink()
                folder.rmdir()
            except (OSError, sqlite3.OperationalError) as exc:
                raise HTTPException(503, "Could not finish deletion. Retry from Projects.") from exc

    @api.post("/{key}/start", status_code=202)
    def start(key: str):
        folder = directory(key)
        with connect(folder) as db:
            db.execute("BEGIN IMMEDIATE")
            state = status(db)
            if state["status"] != "uploading":
                return state
            roles = {r[0] for r in db.execute("SELECT DISTINCT role FROM files")}
            if "policy" not in roles or not roles - {"policy"}:
                raise HTTPException(400, "Add policy PDFs and a review form, guide or APL.")
            state = update(
                db,
                status="queued",
                stage="Queued",
                detail="Waiting for the document processor.",
            )
        submit(folder)
        return state

    def control(key, action):
        with lifecycle, connect(folder := directory(key)) as db:
            db.execute("BEGIN IMMEDIATE")
            state = status(db)
            patch = control_changes(state, action)
            if not patch:
                return state
            state = update(db, **patch)
        if action == "resume":
            submit(folder)
        return state

    @api.post("/{key}/pause")
    def pause(key: str):
        return control(key, "pause")

    @api.post("/{key}/resume")
    def resume(key: str):
        return control(key, "resume")

    @api.post("/{key}/cancel")
    def cancel(key: str):
        return control(key, "cancel")

    @api.get("/{key}/documents/{doc}/pages/{n}")
    def page(key: str, doc: str, n: int):
        with read_project(key) as (_, db):
            data = read_page(db, doc, n) if 1 <= n < 2**31 else None
            if not data:
                raise HTTPException(404, "Page unavailable.")
            return {**data, "snapshot": key}

    @api.get("/{key}/documents/{doc}/pdf")
    def pdf(key: str, doc: str):
        with read_project(key) as (folder, db):
            return pdf_response(db, doc, lambda: (folder / (doc + ".pdf")).read_bytes())

    def query(key, method, *args):
        with read_project(key) as (folder, _):
            return {"hits": method(folder, *args)}

    @api.post("/{key}/search")
    async def search(key: str, request: Request):
        from .project_index import manual

        q = await body_text(request, "q", 2, 300)
        return await run_in_threadpool(query, key, manual, q)

    @api.post("/{key}/related")
    async def alternatives(key: str, request: Request):
        from .project_index import related

        args = await related_request(request)
        return await run_in_threadpool(query, key, related, *args)

    return api


def workspace(api: APIRouter, dist: Path | str) -> FastAPI:
    """Serve project routes and the same-origin web application."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(api)

    # Cloud Run reserves some paths ending in z. Keep the local alias for existing clients.
    @app.get("/health")
    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "private, no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": (
                    "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
                ),
            }
        )
        return response

    # The browser uses hash routes. Register the built UI after the project API.
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("font/woff2", ".woff2")
    app.mount("/", StaticFiles(directory=dist, html=True))
    return app

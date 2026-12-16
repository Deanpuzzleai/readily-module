"""Cloud Run Job entry point. All durable inputs and outputs belong to one project."""

import os
import signal
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import HTTPException

from .cloud_store import OPENAI_MIN_USD, Publisher, clients, upload_time
from .project_store import SCHEMA, connect, status
from .project_worker import InputError, InterruptedReview, process
from .reuse import remember_completed
from .sources import encode


def review_client(limit, *, openai=False):
    from .vertex import VertexReview

    if openai:
        if os.environ.get("READILY_OPENAI") != "1":
            raise RuntimeError("OpenAI review disabled")
        from .openai_review import OpenAIReview

        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OpenAI credential unavailable")
    vertex = VertexReview(os.environ["GOOGLE_CLOUD_PROJECT"], limit)
    if not openai:
        return vertex
    try:
        return OpenAIReview(vertex, key)
    except Exception:
        vertex.close()
        raise


def _open_inputs(publisher, files, state, db):
    db.executescript(SCHEMA)
    db.execute(
        "INSERT INTO state(payload) VALUES(?)",
        (encode(dict(state, status="queued")),),
    )
    for index, file in enumerate(files):
        publisher.check()
        data = file.to_dict()
        publisher.workspace.bucket.blob(data["blob"]).download_to_filename(
            str(publisher.folder / (file.id + ".pdf"))
        )
        db.execute(
            "INSERT INTO files(id,role,name,sha,size,uploaded_at) VALUES(?,?,?,?,?,?)",
            (file.id, data["role"], data["name"], data["sha"], data["size"], upload_time(file)),
        )
        publisher.progress(dict(state, done=index + 1, total=len(files)))
    db.commit()


def run(workspace, key, root):
    try:
        state, claimed = workspace.transition(
            key, "queued", "processing", "Reading PDFs", "Fetching PDFs."
        )
    except HTTPException as exc:
        if exc.status_code == 404:
            return  # Cancelled and deleted while this job was starting.
        raise
    if not claimed:
        return
    ref = workspace.ref(key)
    ai = None
    previous = state.pop("ai", None)
    stopped = False
    try:
        if state.get("assisted"):
            reservation = uuid4().hex
            limit = workspace.allowance(key, reservation=reservation)
            use_openai = state.get("openai") is True
            if limit is not None and limit < (OPENAI_MIN_USD if use_openai else 0.01):
                if limit:
                    workspace.allowance(key, 0, reservation=reservation)
                raise InputError("AI assistance is unavailable. Existing items are preserved.")
            try:
                ai = review_client(limit, openai=use_openai)
            except Exception:
                workspace.allowance(key, 0, reservation=reservation)
                raise InputError(
                    "The AI service could not start. Existing items are preserved."
                ) from None
        with TemporaryDirectory(prefix="readily-") as folder:
            folder = Path(folder)
            publisher = Publisher(workspace, key, folder, previous)
            if ai is not None:
                ai.budget.control = publisher.check
            publisher.check()
            files = list(ref.collection("files").stream())
            if not files or len(files) != state["documents"]:
                raise InputError("Missing uploaded files. Please recreate this project.")
            if state.get("checkpoint"):
                # Work on a disposable copy, never mutate the reader's cached snapshot.
                with workspace.index(key) as source:
                    copyfile(source / "project.sqlite", folder / "project.sqlite")
            with connect(folder, create=True) as db:
                if state.get("checkpoint"):
                    db.execute(
                        "UPDATE state SET payload=?", (encode(dict(state, status="queued")),)
                    )
                    db.commit()
                else:
                    _open_inputs(publisher, files, state, db)
                process(folder, root, db, publish=publisher, ai=ai, control=publisher.check)
                completed = publisher.publish(status(db))
                remember_completed(workspace, files, completed)
    except InterruptedReview:
        stopped = True
    except Exception as error:
        # Preserve the last *published* counters, even if an item write failed.
        message = (
            str(error)
            if isinstance(error, InputError)
            else "Processing stopped. Your completed items are available."
        )
        _, failed = workspace.transition(key, "processing", "failed", "Review stopped", message)
        if not failed:
            stopped = True
            return
        ref.update({"state.error": message})
        if not isinstance(error, InputError):
            print("Project processing error:", type(error).__name__, flush=True)
            raise SystemExit(1) from None
    finally:
        if ai is not None:
            try:
                ai.close()
            finally:
                workspace.allowance(
                    key, ai.budget.spent + ai.budget.reserved, reservation=reservation
                )
        if stopped:
            usage = publisher.usage(ai.budget.stats()) if ai is not None else previous
            workspace.finish_stop(key, usage)


def interrupted(*_):
    raise InterruptedError()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    run(clients(), os.environ["READILY_PROJECT_ID"], Path("runtime"))

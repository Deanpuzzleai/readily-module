"""Cloud Run Job entry point. All durable inputs and outputs belong to one project."""

import os
import signal
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .cloud_store import OPENAI_MIN_USD, Publisher, clients, timestamp, upload_time
from .project_store import SCHEMA, connect, status
from .project_worker import InputError, process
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


def run(workspace, key, root):
    state, claimed = workspace.transition(
        key, "queued", "processing", "Reading PDFs", "Fetching PDFs."
    )
    if not claimed:
        return
    ref = workspace.ref(key)
    ai = None
    try:
        if state.get("assisted"):
            reservation = uuid4().hex
            limit = workspace.allowance(key, reservation=reservation)
            use_openai = state.get("openai") is True
            if limit >= (OPENAI_MIN_USD if use_openai else 0.01):
                try:
                    ai = review_client(limit, openai=use_openai)
                except Exception:
                    workspace.allowance(key, 0, reservation=reservation)
                    state["warnings"].append(
                        "AI initialization failed. This project uses wording matches."
                    )
            else:
                if limit:
                    workspace.allowance(key, 0, reservation=reservation)
                state["warnings"].append(
                    "No AI budget available. This project uses wording matches."
                )
        with TemporaryDirectory(prefix="readily-") as folder:
            folder = Path(folder)
            with connect(folder, create=True) as db:
                db.executescript(SCHEMA)
                db.execute(
                    "INSERT INTO state(payload) VALUES(?)",
                    (encode(dict(state, status="queued")),),
                )
                files = list(ref.collection("files").stream())
                if not files or len(files) != state["documents"]:
                    raise InputError("Missing uploaded files. Please recreate this project.")
                publisher = Publisher(workspace, key, folder)
                for index, file in enumerate(files):
                    data = file.to_dict()
                    workspace.bucket.blob(data["blob"]).download_to_filename(
                        str(folder / (file.id + ".pdf"))
                    )
                    db.execute(
                        "INSERT INTO files(id,role,name,sha,size,uploaded_at) VALUES(?,?,?,?,?,?)",
                        (
                            file.id,
                            data["role"],
                            data["name"],
                            data["sha"],
                            data["size"],
                            upload_time(file),
                        ),
                    )
                    publisher.progress(dict(state, done=index + 1, total=len(files)))
                db.commit()
                process(folder, root, db, publish=publisher, ai=ai)
                completed = dict(status(db), touched=timestamp())
                ref.update({"state": completed})
                remember_completed(workspace, files, completed)
    except Exception as error:
        # Preserve the last *published* counters, even if an item write failed.
        message = (
            str(error)
            if isinstance(error, InputError)
            else "Processing stopped. Your completed items are available."
        )
        ref.update(
            {
                "state.status": "failed",
                "state.stage": "Review stopped",
                "state.error": message,
            }
        )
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


def interrupted(*_):
    raise InterruptedError()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    run(clients(), os.environ["READILY_PROJECT_ID"], Path("runtime"))

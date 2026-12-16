"""A local project owns its files, searchable passages and append-only review queue."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .sources import encode

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE state (payload TEXT NOT NULL, overview TEXT);
CREATE TABLE files (
    id TEXT PRIMARY KEY, role TEXT NOT NULL, name TEXT NOT NULL,
    sha TEXT NOT NULL, size INTEGER NOT NULL, meta TEXT, uploaded_at TEXT,
    UNIQUE(role,sha)
);
CREATE TABLE pages (
    doc TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY(doc,page)
);
CREATE VIRTUAL TABLE terms USING fts5(
    title, body, doc UNINDEXED, page UNINDEXED, start UNINDEXED, end UNINDEXED,
    tokenize='porter unicode61'
);
CREATE TABLE results (seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, item TEXT NOT NULL);
"""


@contextmanager
def connect(folder: Path, *, create=False):
    if not create and not (folder / "project.sqlite").is_file():
        raise FileNotFoundError
    db = sqlite3.connect(folder / "project.sqlite", timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


@contextmanager
def worker_lock(folder):
    """The OS releases this separate SQLite lock even if the worker crashes.

    Keeping it separate leaves the results database open for readers and commits.
    """
    lock = sqlite3.connect(folder / "worker.sqlite", timeout=0)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            yield False
        else:
            yield True
    finally:
        lock.close()


def status(db):
    return json.loads(db.execute("SELECT payload FROM state").fetchone()[0])


def file_record(doc, data, uploaded_at):
    """Only expose display fields. Pending files have no verified PDF access yet."""
    meta = json.loads(data.get("meta") or "{}")
    return dict(
        id=doc,
        name=data["name"],
        role=data["role"],
        size=data["size"],
        uploadedAt=uploaded_at,
        totalPages=meta.get("total_pages"),
        eligible=meta.get("eligible"),
        restricted=meta.get("restricted"),
        code=meta.get("code"),
    )


def inventory(db):
    # Older immutable snapshots predate the per-file upload timestamp.
    return [
        file_record(row["id"], row, row.get("uploaded_at"))
        for row in map(dict, db.execute("SELECT * FROM files ORDER BY role,name COLLATE NOCASE,id"))
    ]


def update(db, **changes):
    # A command and a worker heartbeat can arrive together. Claim the writer
    # before reading so a stale progress record cannot undo a pause or cancel.
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    current = {**status(db), **changes}
    db.execute("UPDATE state SET payload=?", (encode(current),))
    return current


def progress(db, **changes):
    with db:
        return update(db, **changes)


def append(db, kind, item):
    """The ready count and its source-linked item become visible in the same commit."""
    with db:
        db.execute("INSERT INTO results(kind,item) VALUES(?,?)", (kind, encode(item)))
        state = status(db)
        update(db, done=state["done"] + 1, **{kind: item["number"]})


def changes(db, after, *, single=False):
    db.execute("BEGIN")
    project = status(db)
    response = dict(project=project, cursor=after, forms=[], guideReviews=[])
    for row in db.execute(
        "SELECT * FROM results WHERE seq>? ORDER BY seq LIMIT ?", (after, 1 if single else -1)
    ):
        key = "forms" if row["kind"] == "forms" else "guideReviews"
        item = json.loads(row["item"])
        if (
            "curation" not in item
            and "evidence" in item
            and "checks" in item
            and "question" in item
        ):
            from .curation import curate

            item = curate(item)
        response[key].append(item)
        response["cursor"] = row["seq"]
    if after == 0 and (response["cursor"] or project["status"] == "complete"):
        response["base"] = json.loads(db.execute("SELECT overview FROM state").fetchone()[0])
    return response


def read_page(db, doc, n):
    row = db.execute(
        "SELECT f.meta,p.text FROM files f JOIN pages p ON f.id=p.doc WHERE p.doc=? AND p.page=?",
        (doc, n),
    ).fetchone()
    if not row or not row["meta"]:
        return None
    meta = json.loads(row["meta"])
    if not meta["eligible"]:
        return None
    return {**meta, "page": n, "text": row["text"]}

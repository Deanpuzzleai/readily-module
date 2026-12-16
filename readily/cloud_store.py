"""Private workspace. Firestore owns mutable records, Storage holds immutable binary data."""

import json
import math
import os
import re
import sqlite3
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from itertools import batched
from pathlib import Path
from random import uniform
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from uuid import uuid4

from fastapi import HTTPException

from .curation import curate, reference_ranges
from .project_store import connect, file_record, inventory, read_page, status
from .projects import (
    DELETABLE_STATES,
    MAX_FILES,
    MAX_PROJECT,
    control_changes,
    initial_state,
    stop_changes,
)
from .sources import digest, encode

# Minimum useful headroom for a bounded selection request. The meter also
# reserves the actual input and output ceiling before each generation.
OPENAI_MIN_USD = 0.17


def uncapped_ai():
    """Only the server can opt in. Explicit operator allocations stay bounded."""
    return os.getenv("READILY_AI_UNCAPPED") == "1" and not os.getenv("READILY_METER")


def unsettled(project):
    return bool(project.get("hold") or project.get("usagePending"))


def clients():
    from google.cloud import firestore, storage

    project = os.environ["GOOGLE_CLOUD_PROJECT"]
    return Workspace(
        firestore.Client(project=project, database=os.environ["READILY_DATABASE"]),
        storage.Client(project=project).bucket(os.environ["READILY_BUCKET"]),
    )


def transact(db, function):
    from google.cloud import firestore

    return firestore.transactional(function)(db.transaction())


def require(snap, *, deleting=False):
    data = snap.to_dict() if snap.exists else None
    if data is None or (not deleting and data.get("state", {}).get("status") == "deleting"):
        raise HTTPException(404, "Project unavailable.")
    return data


def guard(state, expected):
    if state["status"] != expected:
        raise HTTPException(409, "Project status changed. Reopen the project.")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def upload_time(snapshot):
    # Legacy file records have a server creation timestamp but no uploadedAt field.
    created = getattr(snapshot, "create_time", None)
    return snapshot.to_dict().get("uploadedAt") or (created.isoformat() if created else None)


class Workspace:
    def __init__(self, db, bucket):
        self.db, self.bucket = db, bucket
        self.projects = db.collection("projects")
        self.cache_lock = Lock()
        self.cache = {}

    def ref(self, key):
        if not re.fullmatch(r"[a-f0-9]{32}", key):
            raise HTTPException(404, "Project unavailable.")
        return self.projects.document(key)

    def list_projects(self):
        active = [d.to_dict()["state"] for d in self.projects.stream()]
        return sorted(
            (p for p in active if p["status"] not in ("uploading", "discarded")),
            key=lambda p: p["created"],
            reverse=True,
        )

    def create(self, name, assisted=False, openai=False):
        key = uuid4().hex
        state = dict(
            initial_state(key, name),
            cloud=True,
            mode="Policy search",
            shared=os.environ.get("READILY_ACCESS") == "shared",
            assisted=assisted,
            openai=openai,
        )
        self.ref(key).create(dict(state=state, roles=[], size=0))
        return state

    def add_file(self, key, role, name, raw, upload_id=None):
        ref = self.ref(key)
        checksum = sha256(raw).hexdigest()
        doc = checksum[:16] if role == "policy" else role + "_" + checksum[:16]
        file = ref.collection("files").document(doc)
        guard(require(ref.get())["state"], "uploading")
        # A unique object prevents a losing concurrent upload from deleting the winner.
        blob = self.bucket.blob(f"{key}/pdf/{uuid4().hex}")
        blob.upload_from_string(raw, content_type="application/pdf", if_generation_match=0)

        def register(tx):
            project = require(ref.get(transaction=tx))
            state = project["state"]
            guard(state, "uploading")
            existing = file.get(transaction=tx)
            if existing.exists:
                saved = existing.to_dict()
                if (
                    upload_id
                    and saved.get("uploadId") == upload_id
                    and saved["sha"] == checksum
                    and saved["name"] == name
                ):
                    return False  # The browser lost the first response.
                raise HTTPException(409, "An identical PDF already exists in this section.")
            size = project["size"] + len(raw)
            if state["documents"] >= MAX_FILES or size > MAX_PROJECT:
                raise HTTPException(413, "Use up to 1,000 PDFs and 2 GiB per project.")
            tx.create(
                file,
                dict(
                    role=role,
                    name=name,
                    sha=checksum,
                    size=len(raw),
                    blob=blob.name,
                    uploadedAt=timestamp(),
                    uploadId=upload_id,
                ),
            )
            tx.update(
                ref,
                {
                    "state.documents": state["documents"] + 1,
                    "roles": sorted(set(project["roles"]) | {role}),
                    "size": size,
                },
            )

            return True

        # Firestore retries commit contention, but reads can also be aborted.
        # Reuse this exact object. A timeout may mean a successful commit, so
        # only remove an object after a known rejection or confirmed replay.
        for attempt in range(3):
            try:
                created = transact(self.db, register)
            except HTTPException:
                blob.delete(if_generation_match=blob.generation)
                raise
            except Exception as exc:
                cause = exc.__cause__ if isinstance(exc, ValueError) else exc
                if getattr(getattr(cause, "grpc_status_code", None), "name", None) != "ABORTED":
                    raise
                if attempt == 2:
                    blob.delete(if_generation_match=blob.generation)
                    raise HTTPException(503, "Upload temporarily busy. Retry this PDF.") from exc
                sleep(uniform(0.15, 0.4) * 2**attempt)
            else:
                if created is False:
                    blob.delete(if_generation_match=blob.generation)
                break
        return {"id": doc}

    def discard(self, key):
        # A failed cleanup must be visible and retryable from Projects, even when
        # the browser cancelled during a large upload.
        self.delete_project(key, draft_only=True)

    def delete_project(self, key, *, draft_only=False):
        """Freeze the project first. Keep its list entry until all cleanup succeeds."""
        ref = self.ref(key)

        def freeze(tx):
            project = require(ref.get(transaction=tx), deleting=True)
            if project["state"]["id"] != key:
                raise HTTPException(404, "Project unavailable.")
            if draft_only:
                guard(project["state"], "uploading")
            elif project["state"]["status"] not in DELETABLE_STATES:
                raise HTTPException(409, "Pause or cancel the analysis before deleting it.")
            if unsettled(project):
                raise HTTPException(409, "The worker is finishing. Try again shortly.")
            tx.update(ref, {"state.status": "deleting", "state.canResume": False})
            return project

        project = transact(self.db, freeze)
        try:
            if not draft_only:
                self._clear_reuse(key, project)
            # Never follow an object path supplied by a file or item record.
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_delete_object, self.bucket.list_blobs(prefix=key + "/")))
            with self.cache_lock:
                self.cache.pop(key, None)
            self.prior_ranges.cache_clear()
            self._suggestions.cache_clear()
            # These are flat subcollections. List references without downloading item bodies.
            for group in ref.collections():
                for chunk in batched(group.list_documents(), 350):
                    batch = self.db.batch()
                    for row in chunk:
                        batch.delete(row)
                    batch.commit()
            ref.delete()
        except Exception as exc:
            raise HTTPException(
                503, "Cleanup is incomplete. Retry deletion from Projects."
            ) from exc

    def _clear_reuse(self, key, project):
        # A newer review may have taken over a fingerprint since this query.
        for match in self.db.collection("review_inputs").where("project", "==", key).stream():

            def remove(tx):
                current = match.reference.get(transaction=tx).to_dict() or {}
                if current.get("project") == key:
                    tx.delete(match.reference)

            transact(self.db, remove)

        names = project.get("policyCache")
        state = project["state"]
        if (
            names is None
            and project.get("index")
            and state.get("checkpoint")
            and state.get("assisted")
        ):
            # Older checkpoints predate explicit cache tracking. Save their keys before
            # deleting the snapshot so retries do not depend on it.
            from .reuse import PolicyVectors

            try:
                with self.index(key, deleting=True) as folder, connect(folder) as db:
                    keys = db.execute("SELECT vector_keys FROM review_plan").fetchone()[0]
                    files = db.execute("SELECT id, role, sha FROM files")
                    names = list(PolicyVectors(self.bucket, files, json.loads(keys or "[]")).groups)
            except Exception as exc:
                # A missing or corrupt legacy snapshot cannot identify shared cache
                # keys. It must not prevent removal of the project's own files.
                if getattr(exc, "code", None) != 404 and not (
                    isinstance(exc, HTTPException) and exc.status_code == 409
                ):
                    raise
                names = []
            self.ref(key).update({"policyCache": names})
        if not names:
            return
        unused = set(names)
        for other in self.projects.stream():
            peer = other.to_dict()
            if other.id != key and peer["state"]["status"] != "deleting":
                unused.difference_update(peer.get("policyCache", ()))
        if unused:
            prefix = "derived/policy-vectors/v1/"
            objects = (
                b
                for b in self.bucket.list_blobs(prefix=prefix)
                if b.name.removeprefix(prefix) in unused
            )
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_delete_object, objects))

    def transition(self, key, expected, target, stage, detail):
        ref = self.ref(key)

        def move(tx):
            project = require(ref.get(transaction=tx))
            state = project["state"]
            if state["status"] != expected:
                return state, False
            if expected == "uploading":
                roles = set(project["roles"])
                if "policy" not in roles or not roles - {"policy"}:
                    raise HTTPException(400, "Add policies and a form, guide or All Plan Letter.")
            state.update(status=target, stage=stage, detail=detail, touched=timestamp())
            tx.update(ref, {"state": state})
            return state, True

        return transact(self.db, move)

    def control(self, key, action):
        """Only a successful paused → queued transaction may submit a new job."""
        ref = self.ref(key)

        def change(tx):
            doc = require(ref.get(transaction=tx))
            state = doc["state"]
            changes = control_changes(state, action)
            if not changes:
                return state, False
            resume = changes["status"] == "queued"
            if resume and state.get("assisted"):
                meter = os.getenv("READILY_METER", "inference")
                if unsettled(doc) or doc.get("meter", meter) != meter:
                    raise HTTPException(409, "The prior analysis has not settled.")
                if not uncapped_ai():
                    account = self.db.collection("meter").document(meter)
                    used = (account.get(transaction=tx).to_dict() or {}).get("used", 0)
                    minimum = OPENAI_MIN_USD if state.get("openai") else 0.01
                    if self._available(doc, used) < minimum * 1e6:
                        raise HTTPException(409, "Insufficient remaining AI budget to resume.")
            state.update(changes, touched=timestamp())
            tx.update(ref, {"state": state})
            return state, resume

        return transact(self.db, change)

    def finish_stop(self, key, usage=None, *, launch_failed=False):
        ref = self.ref(key)

        def settle(tx):
            doc = require(ref.get(transaction=tx))
            state = doc["state"]
            if launch_failed:
                if state["status"] != "queued":
                    return state
                state["status"] = "pausing"
            state["checkpoint"] = bool(doc.get("index") and state.get("checkpoint"))
            if changes := stop_changes(state):
                state.update(changes, touched=timestamp())
                if usage:
                    state["ai"] = usage
                if launch_failed:
                    state["detail"] = "Could not resume. Try again."
                tx.update(ref, {"state": state})
            return state

        return transact(self.db, settle)

    def ai_remaining(self):
        """Advisory USD balance after existing holds. Only allowance() can reserve it."""
        try:
            limit = int(float(os.environ["READILY_AI_TOTAL"]) * 1e6)
            doc = self.db.collection("meter").document(os.getenv("READILY_METER", "inference"))
            snap = doc.get(retry=None, timeout=2)
            used = snap.to_dict()["used"] if snap.exists else 0
            if type(used) is not int or used < 0:
                return None
            return max(0, limit - used) / 1e6
        except Exception:
            # Missing configuration or a failed meter read must not block opening projects.
            return None

    @staticmethod
    def _available(project, used):
        total = int(float(os.getenv("READILY_AI_TOTAL", "0")) * 1e6)
        maximum = int(float(os.getenv("READILY_AI_LIMIT", "0")) * 1e6)
        return max(0, min(maximum - project.get("charged", 0), total - used))

    def allowance(self, key, spent=None, *, reservation=None):
        """Atomically reserve across jobs. A crashed worker conservatively retains its hold."""
        if spent is not None:
            if spent < 0:
                raise ValueError("Invalid AI spend")
            self._settle_hold(key, reservation, math.ceil(spent))
            return 0
        # Only a job operator can assign an isolated one-off budget. Persist its
        # name with the reservation so a later reconciliation uses the same ledger.
        meter = os.getenv("READILY_METER", "inference")
        doc = self.db.collection("meter").document(meter)
        ref = self.ref(key)
        uncapped = uncapped_ai()
        execution = os.getenv("CLOUD_RUN_EXECUTION", "")
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", execution):
            execution = None

        def reserve(tx):
            account = doc.get(transaction=tx).to_dict() or {}
            used = account.get("used", 0)
            project = require(ref.get(transaction=tx))
            if unsettled(project) or project.get("meter", meter) != meter:
                return 0
            # Uncapped runs still settle actual usage once, without a dollar hold.
            amount = 0 if uncapped else self._available(project, used)
            if amount or uncapped:
                tx.update(
                    ref,
                    dict(
                        hold=amount,
                        usagePending=uncapped,
                        meter=meter,
                        reservation=reservation,
                        execution=execution,
                        heldAt=timestamp(),
                    ),
                )
                if uncapped:
                    return None
                tx.set(doc, {"used": used + amount})
            return amount / 1e6

        return transact(self.db, reserve)

    def reconcile_hold(self, key, reservation, execution, *, completed_at, confirmed_micros):
        """Operator-only settlement after checking the exact terminal Cloud Run execution."""
        if (
            not reservation
            or not execution
            or type(confirmed_micros) is not int
            or confirmed_micros < 0
        ):
            raise ValueError("Reservation, execution and confirmed total spend are required")
        completed = datetime.fromisoformat(completed_at)
        if not completed.tzinfo or completed > datetime.now(timezone.utc):
            raise ValueError("Invalid execution completion time")
        return self._settle_hold(key, reservation, confirmed_micros, execution, completed)

    def _settle_hold(self, key, reservation, charged, execution=None, completed=None):
        ref = self.ref(key)

        def settle(tx):
            project = require(ref.get(transaction=tx))
            hold = project.get("hold", 0)
            if (
                not unsettled(project)
                or "reservation" not in project
                or project["reservation"] != reservation
            ):
                return False
            doc = self.db.collection("meter").document(project.get("meter", "inference"))
            used = (doc.get(transaction=tx).to_dict() or {}).get("used", 0)
            if type(used) is not int or type(hold) is not int or not 0 <= hold <= used:
                raise ValueError("Inconsistent reservation meter")
            changes = dict(
                hold=0,
                usagePending=False,
                charged=project.get("charged", 0) + charged,
                settledAt=timestamp(),
            )
            if completed is not None:
                if (
                    project.get("execution") != execution
                    or completed < datetime.fromisoformat(project["heldAt"])
                    or (not project.get("usagePending") and charged > hold)
                ):
                    raise ValueError("Execution or spend does not match this reservation")
                changes.update(reconciled=True, executionCompletedAt=completed.isoformat())
                state = project["state"]
                if state["status"] == "processing":
                    changes["state.status"] = "failed"
                    changes["state.stage"] = "Review stopped"
                    changes["state.error"] = (
                        "The worker stopped. Your completed items are available."
                    )
                elif state["status"] in {"pausing", "cancelling"}:
                    # The confirmed terminal job can no longer acknowledge the stop.
                    state["checkpoint"] = bool(project.get("index") and state.get("checkpoint"))
                    changes["state"] = dict(state, **stop_changes(state), touched=timestamp())
            tx.update(ref, changes)
            tx.set(doc, {"used": used - hold + charged})
            return True

        return transact(self.db, settle)

    def drafts(self, key):
        ref = self.ref(key)
        state = require(ref.get())["state"]
        # A reviewer can append an obligation without saving a decision on it.
        # Draft keys alone cannot establish that another tab has the whole queue.
        return {
            "counts": {name: state[name] for name in ("forms", "guides")},
            "drafts": {s.id: s.to_dict() for s in ref.collection("drafts").stream()},
        }

    def project_blob(self, key, kind, name):
        if not isinstance(name, str) or not name.startswith(f"{key}/{kind}/"):
            raise HTTPException(409, "The stored file does not belong to this project.")
        return self.bucket.blob(name)

    def _item(self, key, record):
        data = (
            record.get("data")
            or self.project_blob(key, "items", record.get("object")).download_as_bytes()
        )
        return json.loads(zlib.decompress(data))

    @lru_cache(maxsize=256)
    def _suggestions(self, key, seq):
        # Published items are immutable. Cache only their identifiers, scoped to this project.
        record = require(self.ref(key).collection("items").document(f"{seq:08}").get())
        item = self._item(key, record)
        return record["kind"], item["number"], frozenset(e["id"] for e in item["evidence"])

    def _validate_choices(self, key, state, kind, number, choices):
        suggested = {choice for choice in choices if isinstance(choice, str)}
        manual = [choice for choice in choices if not isinstance(choice, str)]
        if suggested:
            # The publisher interleaves form 1, guide 1, form 2, guide 2, then the longer tail.
            original = state["guides"] - state.get("manualGuides", 0)
            if kind == "form":
                before = min(number - 1, original)
            else:
                before = state["forms"] if number > original else min(number, state["forms"])
            group, row, allowed = self._suggestions(key, number + before)
            if group != kind + "s" or row != number or not suggested <= allowed:
                raise HTTPException(400, "Selection is not evidence for this review item.")
        if manual:
            with self.index(key) as folder, connect(folder) as db:
                for lead in manual:
                    if (
                        not isinstance(lead.get("document"), str)
                        or any(
                            type(lead.get(k)) is not int
                            for k in ("page", "start", "end", "total_pages")
                        )
                        or not 1 <= lead["page"] < 2**31
                    ):
                        raise HTTPException(400, "Invalid manual citation.")
                    page = read_page(db, lead["document"], lead["page"])
                    if (
                        not page
                        or page["role"] != "policy"
                        or not 0 <= lead["start"] < lead["end"] <= len(page["text"])
                        or any(
                            k not in lead or page[k] != lead[k]
                            for k in ("code", "title", "revised", "total_pages")
                        )
                    ):
                        raise HTTPException(400, "Manual citation does not match a policy page.")

    def save(self, key, name, revision, raw):
        ref = self.ref(key)
        match = re.fullmatch(r"(form|guide|block)-([1-9][0-9]{0,6})", name)
        if not match:
            raise HTTPException(404, "Review item unavailable.")
        dst = ref.collection("drafts").document(name)
        state = require(ref.get())["state"]
        kind, number = match[1], int(match[2])
        if number > state.get(kind + "s", 0):
            raise HTTPException(404, "Review item unavailable.")
        if kind != "block":
            self._validate_choices(key, state, kind, number, json.loads(raw)["selected"])

        def write(tx):
            require(ref.get(transaction=tx))
            old = dst.get(transaction=tx).to_dict() or {}
            if revision != old.get("revision", 0):
                raise HTTPException(409, "This draft has changed in another session.")
            value = {"revision": revision + 1, "raw": raw}
            tx.set(dst, value)
            return value

        return transact(self.db, write)

    @lru_cache(maxsize=2)
    def prior_ranges(self, key):
        # Only older, immutable projects need their preview upgraded during reads.
        with self.index(key) as folder, connect(folder) as db:
            return reference_ranges(db.execute("SELECT doc,page,text FROM pages ORDER BY doc,page"))

    def trace(self, key, kind, number):
        if kind not in ("form", "guide") or number < 1 or number > 10_000_000:
            raise HTTPException(404, "Trace unavailable.")
        ref = self.ref(key)
        require(ref.get())
        record = ref.collection("traces").document(f"{kind}-{number}").get()
        return json.loads(zlib.decompress(require(record)["data"]))

    def promote(self, key, block, text):
        """Append a reviewer-created duty without changing a published row or source snapshot."""
        from .project_index import Search
        from .project_worker import verify

        ref = self.ref(key)
        project = require(ref.get())
        guard(project["state"], "complete")
        if block >= project["state"].get("blocks", 0):
            raise HTTPException(404, "Source block unavailable.")
        ledger = json.loads(self.bucket.blob(key + "/overview.json").download_as_bytes())["guide"][
            "ledger"
        ]
        entry = ledger[block]
        if entry["numbers"]:
            raise HTTPException(409, "This source already has a linked obligation.")
        doc, n = entry["document"], entry["source_page"]
        # Resolve repeated phrases in their original reading order. The browser
        # supplies an analyst interpretation, never a quote or a page location.
        with self.index(key) as folder, connect(folder) as db:
            page = read_page(db, doc, n)
            if not page or page["role"] not in ("apl", "guide"):
                raise HTTPException(409, "Regulatory page unavailable.")
            end = 0
            for part in ledger[: block + 1]:
                if (part["document"], part["source_page"]) != (doc, n):
                    continue
                start = page["text"].find(part["text"], end)
                if start < 0:
                    raise HTTPException(409, "The source block could not be verified.")
                end = start + len(part["text"])
            source = dict(
                id=f"{doc}.{n}.{start}.{end}",
                start=start,
                end=end,
                role="source",
                checks=[],
                quote=page["text"][start:end],
                **{
                    k: page[k]
                    for k in ("document", "code", "title", "page", "total_pages", "revised")
                },
            )
            row = Search(db).review(
                dict(
                    question=text,
                    checks=[dict(id=f"manual-{block}", text=text)],
                    source=[source],
                    sourceDate=None,
                    section="Added by reviewer",
                    addedByReviewer=True,
                    warnings=[
                        "Added by a reviewer. Wording search only. Check the source and exceptions."
                    ],
                )
            )
            verify(db, row)
            row = curate(row, self.prior_ranges(key))
        link = ref.collection("additions").document(str(block))
        fingerprint = sha256(text.encode()).hexdigest()

        def write(tx):
            state = require(ref.get(transaction=tx))["state"]
            guard(state, "complete")
            saved = link.get(transaction=tx).to_dict()
            if saved:
                if saved["fingerprint"] != fingerprint:
                    raise HTTPException(
                        409, "This source was already added. Reload to see the saved obligation."
                    )
                return {"number": saved["number"]}
            number = state["guides"] + 1
            seq = state["forms"] + number
            data = zlib.compress(encode(dict(row, number=number)).encode())
            if len(data) > 900_000:
                raise HTTPException(413, "This source block is too large to add.")
            tx.create(link, dict(number=number, fingerprint=fingerprint))
            tx.create(ref.collection("items").document(f"{seq:08}"), dict(kind="guides", data=data))
            state.update(
                guides=number,
                guideTotal=number,
                total=seq,
                done=seq,
                manualGuides=state.get("manualGuides", 0) + 1,
                touched=timestamp(),
            )
            tx.update(ref, {"state": state})
            return {"number": number}

        return transact(self.db, write)

    def changes(self, key, after, limit=50):
        ref = self.ref(key)
        project = require(ref.get())
        state = project["state"]
        end = min(after + limit, state["forms"] + state["guides"])
        if after > end or after < 0:
            raise HTTPException(400, "Invalid cursor.")
        result = dict(project=state, cursor=end, forms=[], guideReviews=[])
        if end > after:
            items = ref.collection("items")
            refs = [items.document(f"{i:08}") for i in range(after + 1, end + 1)]
            rows = sorted(self.db.get_all(refs), key=lambda s: s.id)
            if len(rows) != len(refs):
                raise RuntimeError("Incomplete evidence batch")
            for snap in rows:
                record = require(snap)
                group = "forms" if record["kind"] == "forms" else "guideReviews"
                item = self._item(key, record)
                if state.get("previewVersion", 1) < 2:
                    item = curate(item, self.prior_ranges(key))
                result[group].append(item)
        if not after and (end or state["status"] == "complete"):
            obj = self.bucket.blob(key + "/overview.json")
            result["base"] = json.loads(obj.download_as_bytes())
            if state.get("manualGuides"):
                ledger = result["base"]["guide"]["ledger"]
                for saved in ref.collection("additions").stream():
                    number = saved.to_dict()["number"]
                    if number <= state["guides"]:
                        ledger[int(saved.id)].update(numbers=[number], disposition="mapped")
        return result

    @contextmanager
    def index(self, key, *, deleting=False):
        # A bounded, disposable cache. Only completed, checksum-verified snapshots are opened.
        project = require(self.ref(key).get(), deleting=deleting)
        if "index" not in project:
            raise HTTPException(409, "The policy index is still being prepared.")
        with self.cache_lock:
            entry = self.cache.get(key)
            if not entry:
                entry = TemporaryDirectory(prefix="review-")
                path = Path(entry.name) / "project.sqlite"
                self.bucket.blob(key + "/index.sqlite").download_to_filename(str(path))
                if digest(path) != project["index"]:
                    entry.cleanup()
                    raise HTTPException(409, "The project index failed its integrity check.")
                self.cache[key] = entry
            if len(self.cache) > 2:
                del self.cache[next(iter(self.cache))]
        # Holding entry keeps this directory alive across concurrent evictions.
        yield Path(entry.name)

    def files(self, key):
        ref = self.ref(key)
        project = require(ref.get())
        if "index" not in project:
            return [
                file_record(s.id, s.to_dict(), upload_time(s))
                for s in ref.collection("files").stream()
            ]
        with self.index(key) as folder, connect(folder) as db:
            rows = inventory(db)
        if any(row["uploadedAt"] is None for row in rows):
            times = {s.id: upload_time(s) for s in ref.collection("files").stream()}
            for row in rows:
                row["uploadedAt"] = row["uploadedAt"] or times.get(row["id"])
        return rows

    def pdf(self, key, doc):
        file = require(self.ref(key).collection("files").document(doc).get())
        return self.project_blob(key, "pdf", file.get("blob")).download_as_bytes()


def _delete_object(blob):
    try:
        blob.delete(if_generation_match=blob.generation)
    except Exception as exc:
        if getattr(exc, "code", None) != 404:
            raise


class Publisher:
    """A single job owns the project until success or failure. Each result commits with its cursor."""

    def __init__(self, workspace, key, folder, previous=None):
        self.workspace = workspace
        self.key, self.folder = key, folder
        self.ref = workspace.ref(key)
        self.last_stage, self.last_time = None, 0
        self.previous = previous or {}
        self.control_lock = Lock()
        self.last_check = 0
        self.stopping = False

    def check(self):
        """At most one control read per second across all model and indexing threads."""
        from .project_worker import InterruptedReview

        with self.control_lock:
            if not self.stopping and monotonic() - self.last_check >= 1:
                self.stopping = require(self.ref.get())["state"]["status"] != "processing"
                self.last_check = monotonic()
            if self.stopping:
                raise InterruptedReview()

    def usage(self, current):
        if not self.previous or not current:
            return current or self.previous
        result = dict(current)
        for name, value in self.previous.items():
            if isinstance(value, dict):
                totals = dict(value)
                for k, n in current.get(name, {}).items():
                    totals[k] = totals.get(k, 0) + n
                result[name] = totals
        for name in ("estimatedUSD", "vectorCacheHits"):
            result[name] = self.previous.get(name, 0) + current.get(name, 0)
        if current.get("limitUSD") is not None:
            result["limitUSD"] = self.previous["limitUSD"]
            result["capped"] = self.previous.get("capped", False) or current.get("capped", False)
        return result

    def publish(self, state, *, documents=(), index=None):
        """An item and its cursor are atomic. Never overwrite a concurrent stop request."""
        from .project_worker import InterruptedReview

        state = dict(state, touched=timestamp())
        if usage := self.usage(state.get("ai")):
            state["ai"] = usage

        def write(tx):
            live = require(self.ref.get(transaction=tx))["state"]
            if live["status"] != "processing":
                # The immutable snapshot may have finished uploading during a pause.
                # Keep it for resume, without reopening the queue.
                if index and live["status"] in ("pausing", "cancelling"):
                    preserved = {k: live[k] for k in ("status", "stage", "detail")}
                    tx.update(self.ref, {"state": dict(state, **preserved), "index": index})
                return False
            for ref, data in documents:
                tx.create(ref, data)
            tx.update(self.ref, {"state": state, **({"index": index} if index else {})})
            return True

        if not transact(self.workspace.db, write):
            raise InterruptedReview()
        return state

    def progress(self, state):
        if self.last_stage != state["stage"] or monotonic() - self.last_time > 2:
            self.publish(state)
            self.last_stage, self.last_time = state["stage"], monotonic()

    def index_ready(self, db):
        path = self.folder / "index.sqlite"
        index = sqlite3.connect(path)
        try:
            db.backup(index)
            index.execute("PRAGMA journal_mode=DELETE")
        finally:
            index.close()
        base = db.execute("SELECT overview FROM state").fetchone()[0]
        bucket = self.workspace.bucket
        bucket.blob(self.key + "/overview.json").upload_from_string(
            base, content_type="application/json", if_generation_match=0
        )
        bucket.blob(self.key + "/index.sqlite").upload_from_filename(
            str(path), if_generation_match=0
        )
        self.publish(status(db), index=digest(path))

    def item_ready(self, state, kind, item):
        documents = []
        seq = state["forms"] + state["guides"]
        doc = self.ref.collection("items").document(f"{seq:08}")
        if trace := item.get("analysis", {}).get("trace"):
            data = zlib.compress(encode(trace).encode())
            if not state.get("shared") and len(data) <= 900_000:
                trace_id = f"{kind.removesuffix('s')}-{item['number']}"
                documents.append((self.ref.collection("traces").document(trace_id), {"data": data}))
            item = dict(item, analysis={k: v for k, v in item["analysis"].items() if k != "trace"})
        data = zlib.compress(encode(item).encode())
        record = {"kind": kind}
        if len(data) > 900_000:
            blob = self.workspace.bucket.blob(f"{self.key}/items/{seq}-{uuid4().hex}")
            blob.upload_from_string(data, if_generation_match=0)
            record["object"] = blob.name
        else:
            record["data"] = data
        documents.append((doc, record))
        self.publish(state, documents=documents)

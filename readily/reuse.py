"""Narrow reuse boundaries for completed projects and identical source inputs."""

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from .embeddings import DIM, FORMAT
from .sources import PARSER, encode


def fingerprint(*fields):
    return sha256(encode(fields).encode()).hexdigest()


@lru_cache(maxsize=1)
def runtime_version():
    # Covers parser, prompts, output contracts, provider configuration and ranker
    # revision. An unrelated change may cause a safe miss.
    root = Path(__file__).parent
    return fingerprint(
        PARSER,
        [(p.name, sha256(p.read_bytes()).hexdigest()) for p in sorted(root.glob("*.py"))],
    )


def _manifest(files, state):
    # Filenames supply fallback policy titles in the parser.
    rows = sorted((f["role"], f["name"], f["sha"]) for f in files)
    variant = None
    if state.get("openai"):
        variant = (
            os.getenv("READILY_PARALLEL_TOOLS", "1") == "1",
            os.getenv("READILY_MICROBATCH") == "1",
        )
    return fingerprint(runtime_version(), variant, rows)


def remember_completed(store, files, state):
    """Store a pointer only. The reviewer must choose to reopen a prior project."""
    if (
        state["status"] != "complete"
        or state["mode"] != "AI-assisted review"
        or state.get("ai", {}).get("capped")
        or state.get("incompleteItems")
        or state.get("missingPolicyVectors")
        or state.get("extractionNotices")
    ):
        return
    try:
        key = _manifest((f.to_dict() for f in files), state)
        from .cloud_store import transact

        ref = store.ref(state["id"])
        pointer = store.db.collection("review_inputs").document(key)

        def save(tx):
            current = ref.get(transaction=tx).to_dict() or {}
            if current.get("state", {}).get("status") == "complete":
                tx.set(pointer, {"project": state["id"]})

        transact(store.db, save)
    except Exception:
        # A missing optimization must never turn a successful publication into a failure.
        return


def duplicate_review(store, key):
    ref = store.ref(key)
    state = (ref.get().to_dict() or {}).get("state", {})
    if state.get("status") != "uploading" or not state.get("assisted"):
        return
    files = [f.to_dict() for f in ref.collection("files").stream()]
    if not files or len(files) != state["documents"]:
        return
    signature = _manifest(files, state)
    try:
        record = (
            store.db.collection("review_inputs")
            .document(signature)
            .get(timeout=3, retry=None)
            .to_dict()
        )
    except Exception:
        return
    if not record:
        return
    old = (store.ref(record["project"]).get().to_dict() or {}).get("state", {})
    if (
        old.get("status") != "complete"
        or old.get("mode") != "AI-assisted review"
        or old.get("shared") != state.get("shared")
        or old.get("openai") != state.get("openai")
    ):
        return
    return {"id": record["project"], "name": old["name"]}


class GuideCache:
    """One numeric extraction plan per unchanged guide in this workspace."""

    def __init__(self, publisher, ai, pages, instructions, schema):
        from .vertex import SYSTEM

        self.publisher = publisher
        self.openai = getattr(ai, "sdk_review", False) is True
        self.signature = fingerprint(
            "extract-guide",
            runtime_version(),
            PARSER,
            self.openai,
            ai.model_for("extract-guide"),
            SYSTEM,
            instructions,
            schema,
            pages,
        )
        # Owner pointers in review_inputs are already removed by Workspace.delete_project.
        self.ref = publisher.workspace.db.collection("review_inputs").document(
            "guide-" + self.signature
        )

    @classmethod
    def open(cls, publisher, ai, pages, instructions, schema):
        if publisher is None:
            return None
        try:
            return cls(publisher, ai, pages, instructions, schema)
        except Exception:
            return None

    def load(self):
        try:
            record = self.ref.get(timeout=3, retry=None).to_dict()
            if not record:
                return {}
            source = self.publisher.workspace.ref(record["project"])
            owner = source.get(timeout=3, retry=None).to_dict()["state"]
            current = self.publisher.ref.get(timeout=3, retry=None).to_dict()["state"]
            if (
                owner["status"] not in {"processing", "complete"}
                or current["status"] != "processing"
                or not (owner["assisted"] and current["assisted"])
                or owner["shared"] != current["shared"]
                or owner["openai"] != self.openai
                or current["openai"] != self.openai
            ):
                return {}
            raw = record["plan"]
            if sha256(self.signature.encode() + raw[32:]).digest() != raw[:32]:
                return {}
            result = json.loads(raw[32:])
            return result if isinstance(result, dict) else {}
        except Exception:
            return {}

    def save(self, plan):
        try:
            from .cloud_store import transact

            body = encode(plan).encode()
            if len(body) > 900_000:
                return  # Keep each Firestore document comfortably below 1 MiB.
            raw = sha256(self.signature.encode() + body).digest() + body

            def save(tx):
                state = self.publisher.ref.get(transaction=tx).to_dict()["state"]
                if (
                    state["status"] == "processing"
                    and state["assisted"]
                    and state["openai"] == self.openai
                ):
                    tx.set(self.ref, {"project": self.publisher.key, "plan": raw})

            transact(self.publisher.workspace.db, save)
        except Exception:
            # A cache outage must not block a completed extraction.
            return


class PolicyVectors:
    """Immutable arrays only. All pages, titles, access checks and locators come from the upload."""

    def __init__(self, bucket, files, keys):
        self.bucket = bucket
        digests = {r["id"]: r["sha"] for r in files if r["role"] == "policy"}
        groups = defaultdict(dict)
        for (doc, *_), key in keys:
            groups[doc][key] = None
        self.groups = {}
        for doc, hashes in groups.items():
            ids = sorted(hashes)
            identity = fingerprint("vectors-v1", PARSER, FORMAT, digests[doc], ids)
            self.groups[identity] = ids
        self.reused = set()

    def _blob(self, name):
        return self.bucket.blob("derived/policy-vectors/v1/" + name)

    def _read(self, name):
        try:
            raw = self._blob(name).download_as_bytes(timeout=5, retry=None)
            ids = self.groups[name]
            if len(raw) != 32 + 4 * DIM * len(ids):
                return None
            if sha256(name.encode() + raw[32:]).digest() != raw[:32]:
                return None
            matrix = np.frombuffer(raw, dtype="<f4", offset=32).reshape((len(ids), DIM))
            if not np.allclose(np.linalg.norm(matrix, axis=1), 1, rtol=1e-5):
                return None
            return dict(zip(ids, matrix, strict=True))
        except Exception:
            return None

    def load(self):
        found = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            for name, rows in zip(self.groups, pool.map(self._read, self.groups), strict=True):
                if rows:
                    self.reused.add(name)
                    found.update(rows)
        return found

    def save(self, db):
        remaining = self.groups.keys() - self.reused
        if not remaining:
            return
        vectors = dict(db.execute("SELECT fingerprint, vector FROM vectors"))

        def write(name):
            try:
                body = b"".join(vectors[k] for k in self.groups[name])
                raw = sha256(name.encode() + body).digest() + body
                self._blob(name).upload_from_string(
                    raw, if_generation_match=0, timeout=5, retry=None
                )
            except Exception:
                # Incomplete document, concurrent writer, or temporary storage failure.
                return

        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(write, remaining))

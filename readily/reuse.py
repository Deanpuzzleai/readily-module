"""Narrow reuse boundaries for completed projects and identical policy inputs."""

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

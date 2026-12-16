"""Isolated cloud storage for project and worker tests."""

from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from readily import cloud_store


class Ref:
    """Path-based references with detached snapshots, including unordered batch reads."""

    def __init__(self, records, path=()):
        self.records, self.path = records, path

    def collection(self, name):
        return Ref(self.records, self.path + (name,))

    document = collection

    def get(self, transaction=None, *, retry=None, timeout=None):
        data = deepcopy(self.records.get(self.path))
        return SimpleNamespace(
            id=self.path[-1], reference=self, exists=data is not None, to_dict=lambda: data
        )

    def stream(self):
        return [Ref(self.records, p).get() for p in self.records if p[:-1] == self.path]

    def where(self, field, op, value):
        assert op == "=="
        return SimpleNamespace(
            stream=lambda: [row for row in self.stream() if row.to_dict().get(field) == value]
        )

    def collections(self):
        return [
            self.collection(name) for name in {p[-2] for p in self.records if p[:-2] == self.path}
        ]

    def list_documents(self):
        return [row.reference for row in self.stream()]

    def get_all(self, refs):
        return [ref.get() for ref in reversed(refs)]

    def set(self, data):
        self.records[self.path] = deepcopy(data)

    def create(self, data):
        assert self.path not in self.records
        self.set(data)

    def update(self, changes):
        for field, value in changes.items():
            target = self.records[self.path]
            *path, key = field.split(".")
            for name in path:
                target = target[name]
            target[key] = deepcopy(value)

    def delete(self):
        del self.records[self.path]

    def batch(self):
        return Batch()


class Batch:
    def __init__(self):
        self.writes = []

    def create(self, ref, data):
        self.writes.append(partial(ref.create, data))

    def set(self, ref, data):
        self.writes.append(partial(ref.set, data))

    def update(self, ref, data):
        self.writes.append(partial(ref.update, data))

    def delete(self, ref):
        self.writes.append(ref.delete)

    def commit(self):
        for write in self.writes:
            write()


def transact(db, fn):
    tx = db.batch()
    result = fn(tx)
    tx.commit()
    return result


class Bucket(dict):
    def blob(self, name):
        def upload(data, *, if_generation_match, content_type=None, retry=None, timeout=None):
            assert if_generation_match == 0 and name not in self
            self[name] = data.encode() if isinstance(data, str) else data

        return SimpleNamespace(
            name=name,
            generation=1,
            upload_from_string=upload,
            upload_from_filename=lambda path, **kw: upload(Path(path).read_bytes(), **kw),
            download_as_bytes=lambda **options: self[name],
            download_to_filename=lambda path: Path(path).write_bytes(self[name]),
            delete=lambda if_generation_match: self.pop(name),
        )

    def list_blobs(self, prefix):
        return [self.blob(name) for name in self if name.startswith(prefix)]


@pytest.fixture
def cloud_workspace(monkeypatch):
    monkeypatch.setattr(cloud_store, "transact", transact)
    store = cloud_store.Workspace(Ref({}), Bucket())
    yield store
    for entry in store.cache.values():
        entry.cleanup()

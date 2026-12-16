"""Guide reuse must keep source locations, reviewer state and storage boundaries local."""

from types import SimpleNamespace

import pytest

from readily import assisted_text, reuse
from readily.project_text import extract

PAGE = "Staff must not export files and print records."
SPLIT = {
    "rows": [
        dict(id=1, context=[], parts=["Staff must not export files"]),
        dict(id=1, context=[], parts=["Staff must not", "print records."]),
    ],
    "uncertain": [],
}


class Model:
    sdk_review = True
    model = "test"
    response = SPLIT

    def __init__(self):
        self.calls = []

    def map(self, function, batch):
        return list(map(function, batch))

    def model_for(self, task):
        return self.model

    def ask(self, task, instructions, payload, schema, **kwargs):
        self.calls.append(payload["targets"][0][0])
        return self.response


def project(store, openai=True):
    key = store.create("Private project", assisted=True, openai=openai)["id"]
    ref = store.ref(key)
    ref.update({"state.status": "processing"})
    return SimpleNamespace(key=key, ref=ref, workspace=store)


def run(owner, ai, page=PAGE, role="guide"):
    pages = [page]
    return assisted_text.enhance(
        role, pages, *extract(role, pages), ai, lambda *_: None, publisher=owner
    )


def test_unchanged_guide_replays_source_offsets_and_cleans_up_on_delete(cloud_workspace):
    ai = Model()
    owner = project(cloud_workspace)
    first = run(owner, ai)
    owner.ref.update({"state.status": "complete"})
    records = cloud_workspace.db.collection("review_inputs")
    (record,) = records.stream()
    raw = record.to_dict()["plan"]
    assert b"Staff" not in raw and b"Private project" not in raw
    assert [item["question"] for item in first[0]] == [
        "Staff must not export files",
        "Staff must not print records.",
    ]
    other = project(cloud_workspace)
    assert run(other, ai) == first
    assert ai.calls == [1]
    cloud_workspace.delete_project(owner.key)
    assert not records.stream()
    assert run(other, ai) == first
    assert ai.calls == [1, 1]


@pytest.mark.parametrize("changed", ["model", "provider", "prompt", "parser", "code", "scope"])
def test_invalidate_changed_extraction(cloud_workspace, monkeypatch, changed):
    ai = Model()
    owner = project(cloud_workspace)
    run(owner, ai)
    if changed == "model":
        ai.model = "different"
    elif changed == "provider":
        ai.sdk_review = False
    elif changed == "prompt":
        monkeypatch.setattr(assisted_text, "_GUIDE", "new task")
    elif changed == "parser":
        monkeypatch.setattr(reuse, "PARSER", "new parser")
    elif changed == "code":
        monkeypatch.setattr(reuse, "runtime_version", lambda: "new code")
    else:
        shared = owner.ref.get().to_dict()["state"]["shared"]
        owner.ref.update({"state.shared": not shared})
    run(project(cloud_workspace, ai.sdk_review), ai)
    assert ai.calls == [1, 1]


def test_ignore_non_guide_sources_changed_whitespace_and_missing_storage(cloud_workspace):
    ai = Model()
    owner = project(cloud_workspace)
    run(owner, ai)
    run(owner, ai, role="apl")
    run(owner, ai, " " + PAGE)
    run(SimpleNamespace(), ai)
    assert ai.calls == [1] * 4


def test_deleting_owner_cannot_supply_or_recreate_a_plan(cloud_workspace):
    owner, ai = project(cloud_workspace), Model()
    run(owner, ai)
    owner.ref.update({"state.status": "deleting"})
    run(project(cloud_workspace), ai)
    run(owner, ai)
    assert ai.calls == [1, 1, 1]
    (record,) = cloud_workspace.db.collection("review_inputs").stream()
    assert record.to_dict()["project"] != owner.key


def test_revalidate_offsets_after_checksum(cloud_workspace):
    owner, ai = project(cloud_workspace), Model()
    cache = reuse.GuideCache.open(owner, ai, [PAGE], assisted_text._GUIDE, assisted_text._SCHEMA)
    cache.save({"1": [[[1, [], [[0, 9999]]]], []]})
    assert run(project(cloud_workspace), ai) == run(None, Model())
    assert ai.calls == [1]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        dict(rows=[], uncertain=[99]),
        dict(rows=[dict(id=1, context=[], parts=["Staff must"])], uncertain=[]),
        dict(rows=[dict(id=1, context=[], parts=["invented"])], uncertain=[]),
    ],
)
def test_failed_or_incomplete_windows_are_retried(cloud_workspace, bad):
    ai = Model()
    ai.response = bad
    run(project(cloud_workspace), ai)
    assert not cloud_workspace.db.collection("review_inputs").stream()
    ai.response = SPLIT
    run(project(cloud_workspace), ai)
    assert ai.calls == [1, 1]


def test_reuse_only_verified_windows_and_recover_from_corruption(cloud_workspace):
    page = "\n".join(f"Staff must log item {i}." for i in range(40))
    ai = Model()
    ai.response = dict(rows=[dict(id=1, context=[], parts=[])], uncertain=[])
    owner = project(cloud_workspace)
    run(owner, ai, page)
    assert ai.calls == [1, 35]
    ai.response = dict(rows=[], uncertain=[])
    other = project(cloud_workspace)
    recovered = run(other, ai, page)
    assert ai.calls == [1, 35, 35]
    (record,) = cloud_workspace.db.collection("review_inputs").stream()
    record.reference.update({"plan": b"corrupt"})
    assert run(other, ai, page) == recovered
    assert ai.calls == [1, 35, 35, 1, 35]

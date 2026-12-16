"""Cloud routes and worker with in-memory Firestore and Storage stand-ins."""

import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from secrets import token_urlsafe
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from readily import cloud_app, cloud_store, cloud_worker, gate, project_worker

pytestmark = pytest.mark.anyio
PROJECTS = "/api/projects"
POLICY = "Policy: AA.1000\nTitle: Appeals\nStaff shall record each appeal within five working days."
FORM = "1. Does the plan record each appeal?\n2. How are appeal deadlines extended?"


@pytest.fixture
async def api(monkeypatch, tmp_path, cloud_workspace):
    monkeypatch.setattr(project_worker, "_extract", lambda raw: [raw.split(b"\n", 1)[1].decode()])
    jobs = []
    app = FastAPI()
    app.include_router(cloud_app.router(cloud_workspace, submit=jobs.append))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        yield SimpleNamespace(client=client, store=cloud_workspace, jobs=jobs, root=tmp_path)


async def upload(client, url, role, text):
    return await client.put(
        url + "/files",
        params={"role": role},
        content=b"%PDF-1.7\n" + text.encode(),
        headers={"Content-Type": "application/pdf", "X-Readily-File": role + ".pdf"},
    )


async def submit(api, policy=POLICY):
    client = api.client
    result = await client.post(PROJECTS, json={"name": "Review"})
    key = result.json()["id"]
    url = f"{PROJECTS}/{key}"
    for role, text in (
        ("policy", policy),
        ("form", FORM),
        ("guide", "Plans must record appeals within five working days."),
    ):
        assert (await upload(client, url, role, text)).status_code == 201
    assert (await client.post(url + "/start")).json()["status"] == "queued"
    return key, url


async def test_stop_before_claim_is_idempotent_and_cancel_is_final(api):
    key, url = await submit(api)
    for _ in range(2):
        response = await api.client.post(url + "/pause")
        assert response.json()["status"] == "paused" and response.json()["canResume"]
    cloud_worker.run(api.store, key)
    assert (await api.client.get(url)).json()["cursor"] == 0
    assert (await api.client.post(url + "/cancel")).json()["status"] == "cancelled"
    assert (await api.client.post(url + "/resume")).status_code == 409
    assert api.jobs == [key]


async def test_project_delete_is_scoped_and_removes_durable_results(api):
    key, url = await submit(api)
    store = api.store
    other, other_url = await submit(api)
    for name in (key, other):
        cloud_worker.run(store, name)
        ref = store.ref(name)
        for group in ("drafts", "additions", "traces"):
            ref.collection(group).document("one").set({"data": b"test"})
        ref.update({"policyCache": [name, "common"]})
        store.bucket[name + "/items/large"] = b"large"
        store.bucket["derived/policy-vectors/v1/" + name] = b"vectors"
        store.db.collection("review_inputs").document(name).set({"project": name})
    store.bucket["derived/policy-vectors/v1/common"] = b"common"
    meter = store.db.collection("meter").document("inference")
    meter.set({"used": 123})
    with store.index(key) as folder:
        assert (folder / "project.sqlite").exists()
    # A different project's object path must never be trusted as a deletion target.
    store.ref(key).collection("files").document("bad").set({"blob": other + "/index.sqlite"})
    other_files = {k: v for k, v in store.bucket.items() if k.startswith(other + "/")}
    other_data = (await api.client.get(other_url)).json()
    assert (await api.client.delete(url)).status_code == 409
    assert (await api.client.delete(url + "/permanent")).status_code == 204
    assert (await api.client.get(url)).status_code == 404
    assert (await api.client.delete(url + "/permanent")).status_code == 404
    assert not any(k.startswith(key + "/") for k in store.bucket)
    assert not any(path[:2] == ("projects", key) for path in store.db.records)
    assert key not in store.cache
    assert "derived/policy-vectors/v1/" + key not in store.bucket
    assert store.bucket["derived/policy-vectors/v1/common"] == b"common"
    assert store.bucket["derived/policy-vectors/v1/" + other] == b"vectors"
    assert meter.get().to_dict() == {"used": 123}
    assert [s.to_dict() for s in store.db.collection("review_inputs").stream()] == [
        {"project": other}
    ]
    assert other_files and all(store.bucket[k] == v for k, v in other_files.items())
    assert (await api.client.get(other_url)).json() == other_data


@pytest.mark.parametrize("state", ["uploading", "queued", "processing", "pausing", "cancelling"])
async def test_delete_rejects_unsettled_projects(api, state):
    key, url = await submit(api)
    api.store.ref(key).update({"state.status": state})
    assert (await api.client.delete(url + "/permanent")).status_code == 409
    assert len(api.store.files(key)) == 3
    assert api.store.ref(key).get().to_dict()["state"]["status"] == state


@pytest.mark.parametrize("draft", [True, False])
async def test_failed_cleanup_stays_blocked_until_retried(api, monkeypatch, draft):
    if draft:
        key = api.store.create("Draft")["id"]
        url = f"{PROJECTS}/{key}"
        assert (await upload(api.client, url, "policy", POLICY)).status_code == 201
    else:
        key, url = await submit(api)
        assert (await api.client.post(url + "/pause")).json()["status"] == "paused"
    store = api.store
    original = cloud_store._delete_object
    target = next(iter(store.bucket))

    def interrupted(obj):
        if obj.name == target:
            raise OSError("temporary failure")
        original(obj)

    monkeypatch.setattr(cloud_store, "_delete_object", interrupted)
    assert (await api.client.delete(url if draft else url + "/permanent")).status_code == 503
    assert target in store.bucket
    assert (await api.client.get(PROJECTS)).json()["projects"][0]["status"] == "deleting"
    assert (await api.client.get(url + "/files")).status_code == 404
    assert (await api.client.post(url + "/start")).status_code == 404
    assert (await api.client.post(url + "/resume")).status_code == 404
    assert (await api.client.get(url)).status_code == 404
    monkeypatch.setattr(cloud_store, "_delete_object", original)
    assert (await api.client.delete(url + "/permanent")).status_code == 204
    assert not store.bucket and not store.db.records


async def test_storage_pointers_cannot_read_another_project(api):
    key, url = await submit(api)
    other, _ = await submit(api)
    cloud_worker.run(api.store, key)
    ref = api.store.ref(key)
    policy = next(r for r in ref.collection("files").stream() if r.to_dict()["role"] == "policy")
    # Even identical PDFs uploaded to two projects must use their own object.
    peer = api.store.ref(other).collection("files").document(policy.id).get().to_dict()
    policy.reference.update({"blob": peer["blob"]})
    assert (await api.client.get(f"{url}/files/{policy.id}")).status_code == 409
    first = ref.collection("items").document("00000001")
    path = other + "/items/large"
    api.store.bucket[path] = first.get().to_dict()["data"]
    first.set({"kind": "forms", "object": path})
    assert (await api.client.get(url)).status_code == 409


async def test_cancelled_project_can_be_removed_only_after_settlement(api):
    key, url = await submit(api)
    assert (await api.client.post(url + "/cancel")).json()["status"] == "cancelled"
    api.store.ref(key).update({"hold": 123})
    assert (await api.client.delete(url + "/permanent")).status_code == 409
    api.store.ref(key).update({"hold": 0})
    assert (await api.client.delete(url + "/permanent")).status_code == 204
    cloud_worker.run(api.store, key)  # A delayed worker cannot revive a deleted project.
    assert not api.store.bucket
    assert not api.store.ref(key).get().exists


async def test_pause_after_publication_reuses_snapshot_and_retains_results(api, monkeypatch):
    key, url = await submit(api)
    original = cloud_store.Publisher.item_ready

    def pause_after_one(publisher, state, kind, item):
        original(publisher, state, kind, item)
        if state["forms"] + state["guides"] == 1:
            assert api.store.control(key, "pause")[0]["status"] == "pausing"

    monkeypatch.setattr(cloud_store.Publisher, "item_ready", pause_after_one)
    cloud_worker.run(api.store, key)
    paused = (await api.client.get(url)).json()
    assert paused["cursor"] == 1 and paused["project"]["status"] == "paused"
    assert paused["project"]["checkpoint"] and paused["project"]["canResume"]
    for _ in range(2):
        assert (await api.client.post(url + "/resume")).json()["status"] == "queued"
    assert api.jobs == [key, key]
    monkeypatch.setattr(project_worker, "_extract", lambda _: pytest.fail("Repeated extraction"))
    cloud_worker.run(api.store, key)
    complete = (await api.client.get(url)).json()
    assert complete["project"]["status"] == "complete" and complete["cursor"] == 3
    assert complete["forms"][0] == paused["forms"][0]
    assert [f["number"] for f in complete["forms"]] == [1, 2]
    assert (await api.client.post(url + "/cancel")).status_code == 409


async def test_cancel_wins_race_with_immutable_index_upload(api, monkeypatch):
    key, url = await submit(api)
    publish = cloud_store.Publisher.index_ready

    def cancel(publisher, db):
        api.store.control(key, "pause")
        assert api.store.control(key, "cancel")[0]["status"] == "cancelling"
        publish(publisher, db)

    monkeypatch.setattr(cloud_store.Publisher, "index_ready", cancel)
    cloud_worker.run(api.store, key)
    view = (await api.client.get(url)).json()
    assert view["cursor"] == 0 and view["project"]["status"] == "cancelled"
    assert (await api.client.post(url + "/resume")).status_code == 409


async def test_resume_submission_failure_restores_paused_state(api):
    key, url = await submit(api)
    await api.client.post(url + "/pause")
    api.store.control(key, "resume")
    assert api.store.finish_stop(key, launch_failed=True)["status"] == "paused"
    assert api.store.control(key, "resume")[1]
    api.store.transition(key, "queued", "processing", "Reading PDFs", "Starting")
    assert api.store.finish_stop(key, launch_failed=True)["status"] == "processing"


@pytest.mark.parametrize("uncapped", [True, False])
async def test_ai_stop_blocks_new_calls_and_carries_usage_into_resume(api, monkeypatch, uncapped):
    from readily.vertex import Allowance

    monkeypatch.setenv("READILY_AI_TOTAL", "1")
    monkeypatch.setenv("READILY_AI_LIMIT", "1")
    monkeypatch.setenv("READILY_AI_UNCAPPED", "1" if uncapped else "0")
    key, url = await submit(api)
    api.store.ref(key).update({"state.assisted": True})
    limits = []

    def client(limit, **kwargs):
        limits.append(limit)
        return SimpleNamespace(budget=Allowance(limit), close=lambda: None)

    def simulated(folder, db, *, publish, ai, control):
        budget = ai.budget
        cost = 7_125_000 if uncapped else 125_000
        budget.hold("review", cost + 25_000)
        budget.settle(cost + 25_000, cost, False, task="review")
        if len(limits) == 1:
            api.store.control(key, "pause")
            publish.last_check = 0
            budget.hold("review", 100)
            pytest.fail("Sent another request after stopping")
        project_worker.update(db, status="complete", ai=budget.stats())

    monkeypatch.setattr(cloud_worker, "review_client", client)
    monkeypatch.setattr(cloud_worker, "process", simulated)
    cloud_worker.run(api.store, key)
    assert (await api.client.get(url)).json()["project"]["status"] == "paused"
    assert (await api.client.post(url + "/resume")).status_code == 200
    cloud_worker.run(api.store, key)
    record = api.store.ref(key).get().to_dict()
    stats = record["state"]["ai"]
    assert stats["calls"]["review"] == 2 and not stats["capped"]
    assert not cloud_store.unsettled(record)
    if uncapped:
        assert limits == [None, None] and stats["limitUSD"] is None
        assert stats["estimatedUSD"] == 14.25
        assert record["charged"] == 14_250_000
        api.store.allowance(key, 1_000, reservation=record["reservation"])
        meter = api.store.db.collection("meter").document("inference")
        assert meter.get().to_dict()["used"] == 14_250_000
    else:
        assert limits == [1, 0.875] and stats["limitUSD"] == 1
        assert stats["estimatedUSD"] == 0.25 and api.store.ai_remaining() == 0.75


async def test_uncapped_requires_server_opt_in_and_still_requires_provider_choice(api, monkeypatch):
    monkeypatch.setenv("READILY_ACCESS", "shared")
    monkeypatch.setenv("READILY_AI_UNCAPPED", "1")
    monkeypatch.setenv("READILY_OPENAI", "1")
    api.store.db.collection("meter").document("inference").set({"used": 10_000_000})
    app = FastAPI()
    app.include_router(cloud_app.router(api.store, submit=api.jobs.append))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        listing = (await client.get(PROJECTS)).json()
        assert listing["aiUncapped"] and listing["openaiAvailable"]
        assert "aiLimit" not in listing and "aiRemaining" not in listing
        for params in ("", "?assisted=true", "?assisted=true&openai=true"):
            result = await client.post(PROJECTS + params, json={"name": "Review"})
            assert result.status_code == 201
            assert result.json()["assisted"] == bool(params)
            assert result.json()["openai"] == ("openai" in params)
        monkeypatch.setenv("READILY_METER", "operator")
        assert not cloud_store.uncapped_ai()


async def test_openai_project_uses_sdk_for_both_routes_and_publishes_verified_quotes(
    api, monkeypatch
):
    import numpy as np

    from readily import agent_review, vertex
    from readily.embeddings import DIM
    from readily.openai_review import ASTRA, OpenAIReview

    for name in ("READILY_AI_TOTAL", "READILY_AI_LIMIT", "READILY_OPENAI"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "local")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    budget = vertex.Allowance(1)
    base = SimpleNamespace(
        budget=budget,
        vector=lambda text: np.ones(DIM, dtype="<f4") / np.sqrt(np.float32(DIM)),
        map=lambda fn, rows, **kwargs: list(map(fn, rows)),
        close=lambda: None,
    )
    monkeypatch.setattr(vertex, "VertexReview", lambda *args: base)

    def prepare(self, task, instructions, payload, *args, **kwargs):
        if task.startswith("extract"):
            rows = (
                []
                if task == "extract-form"
                else [dict(id=i, parts=[text], context=[]) for i, text in payload["targets"]]
            )
            return dict(rows=rows, uncertain=[])
        assert task == "expand"
        return dict(alternative="recording deadlines", competing="appeal extensions", facets=[])

    def model(request):
        assert json.loads(request.content)["store"] is False
        answer = dict(
            passages=[dict(id=1, first=1, last=1, links=[dict(check=1, relation="direct")])],
            concerns=[],
            unlinked=[],
        )
        msg = dict(
            id="msg_1",
            type="message",
            role="assistant",
            status="completed",
            content=[dict(type="output_text", annotations=[], text=json.dumps(answer))],
        )
        return httpx.Response(
            200,
            json=dict(
                id="resp_test",
                object="response",
                created_at=1,
                model=ASTRA,
                status="completed",
                tools=[],
                output=[msg],
                tool_choice="auto",
                parallel_tool_calls=True,
                usage=dict(
                    input_tokens=130,
                    output_tokens=30,
                    total_tokens=160,
                    input_tokens_details=dict(cached_tokens=0, cache_write_tokens=0),
                    output_tokens_details=dict(reasoning_tokens=0),
                ),
            ),
        )

    monkeypatch.setattr(OpenAIReview, "ask", prepare)
    monkeypatch.setattr(
        agent_review, "_run", partial(agent_review._run, transport=httpx.MockTransport(model))
    )
    key = api.store.create("Appeals", True, True)["id"]
    url = PROJECTS + "/" + key
    for role, text in (
        ("policy", POLICY),
        ("form", FORM.splitlines()[0]),
        ("guide", "Plans must record appeals within five working days."),
    ):
        assert (await upload(api.client, url, role, text)).status_code == 201
    assert (await api.client.post(url + "/start")).status_code == 202
    cloud_worker.run(api.store, key)
    result = (await api.client.get(url)).json()
    assert result["project"]["status"] == "complete"
    assert result["project"]["ai"]["calls"] == {"investigate": 2}
    for path, rows in [("form", result["forms"]), ("guide", result["guideReviews"])]:
        assert len(rows) == 1 and rows[0]["analysis"]["status"] == "complete"
        assert rows[0]["evidence"][0]["quote"] in POLICY
        assert rows[0]["analysis"]["relations"] == "v1"
        assert rows[0]["evidence"][0]["directChecks"] == [rows[0]["checks"][0]["id"]]
        trace = (await api.client.get(url + "/traces/" + path + "/1")).json()
        assert trace["runtime"] == "agents_sdk" and trace["agentTools"] == []
    assert budget.reserved == 0 and budget.spent == 4480


@pytest.mark.parametrize("reason", ["incompleteItems", "extractionNotices", "missingPolicyVectors"])
async def test_partial_project_is_never_a_reuse_shortcut(api, reason):
    from readily.reuse import remember_completed

    state = api.store.create("Example", True)
    state.update(status="complete", mode="AI-assisted review")
    state[reason] = 1
    remember_completed(api.store, [], state)
    assert not api.store.db.collection("review_inputs").stream()


async def test_duplicate_upload_never_queues_twice_and_fresh_review_only_reuses_vectors(
    api, monkeypatch
):
    import numpy as np

    from readily.embeddings import DIM
    from readily.vertex import Allowance

    class Review:
        def __init__(self, *_args, **_kwargs):
            self.budget = Allowance(1)
            self.map = lambda fn, rows, **options: list(map(fn, rows))
            self.close = lambda: None

        def vector(self, text):
            if text.startswith("title:"):
                embeds.append(text)
            return np.ones(DIM, dtype="<f4") / np.sqrt(np.float32(DIM))

        def ask(self, task, *_, **kwargs):
            if task.startswith("extract"):
                return {"rows": [], "uncertain": []}
            if task == "expand":
                return dict(alternative="appeal record", competing="delayed notices")
            assert task == "select"
            selections.append(1)
            return {"passages": []}

    monkeypatch.setenv("READILY_AI_TOTAL", "1")
    monkeypatch.setenv("READILY_AI_LIMIT", "1")
    monkeypatch.setattr(cloud_worker, "review_client", Review)
    embeds, selections = [], []

    async def draft(form=FORM, policy=POLICY, openai=False):
        key = api.store.create("Appeals", True, openai)["id"]
        url = PROJECTS + "/" + key
        for role, text in (("policy", policy), ("form", form)):
            assert (await upload(api.client, url, role, text)).status_code == 201
        return key, url + "/start"

    first, start = await draft()
    assert (await api.client.post(start)).status_code == 202
    cloud_worker.run(api.store, first)
    assert len(embeds) == 1 and len(selections) == 2
    second, start = await draft()
    duplicate = await api.client.post(start)
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["duplicate"] == {"id": first, "name": "Appeals"}
    assert api.jobs == [first]
    assert (await api.client.post(start + "?fresh=true")).status_code == 202
    assert (await api.client.post(start)).status_code == 202
    assert api.jobs == [first, second]
    cloud_worker.run(api.store, second)
    assert len(embeds) == 1 and len(selections) == 4
    assert api.store.ref(second).get().to_dict()["state"]["reusedPolicyVectors"] == 1
    assert api.store.drafts(second)["drafts"] == {}
    for key, url in (await draft(form=FORM + " revised"), await draft(openai=True)):
        assert (await api.client.post(url)).status_code == 202
    key, url = await draft(policy=POLICY + " Changed.")
    assert (await api.client.post(url)).status_code == 202
    cloud_worker.run(api.store, key)
    assert len(embeds) == 2
    blobs = [k for k in api.store.bucket if k.startswith("derived/")]
    assert len(blobs) == 2
    for b in blobs:
        api.store.bucket[b] = b"damaged"
    key, url = await draft(form="1. Does the plan record appeal deadlines?")
    assert (await api.client.post(url)).status_code == 202
    cloud_worker.run(api.store, key)
    assert len(embeds) == 3
    # Reconstruct legacy cache membership from the checkpoint. The newer
    # project's shared vectors must remain until the last user deletes them.
    api.store.ref(first).update({"policyCache": None})
    cache = api.store.ref(second).get().to_dict()["policyCache"]
    assert len(cache) == 1
    name = "derived/policy-vectors/v1/" + cache[0]
    for old in (first, second):
        assert (await api.client.delete(f"{PROJECTS}/{old}/permanent")).status_code == 204
        assert name in api.store.bucket
    assert (await api.client.delete(f"{PROJECTS}/{key}/permanent")).status_code == 204
    assert name not in api.store.bucket


@pytest.mark.parametrize("recover", [True, False])
async def test_upload_retries_aborted_transaction_without_reuploading(api, monkeypatch, recover):
    class Aborted(Exception):
        grpc_status_code = SimpleNamespace(name="ABORTED")

    key = api.store.create("Folder")["id"]
    transact = cloud_store.transact
    objects = []

    def contention(db, register):
        objects.append(list(api.store.bucket))
        if len(objects) == 1:
            raise Aborted()
        if not recover or len(objects) == 2:
            raise ValueError("transaction retries exhausted") from Aborted()
        return transact(db, register)

    monkeypatch.setattr(cloud_store, "sleep", lambda _: None)
    monkeypatch.setattr(cloud_store, "transact", contention)
    response = await upload(api.client, PROJECTS + "/" + key, "policy", POLICY)
    assert len(objects) == 3 and objects[0] == objects[1] == objects[2]
    assert response.status_code == (201 if recover else 503)
    assert len(api.store.bucket) == len(api.store.files(key)) == int(recover)


async def test_lost_upload_response_is_replayable_without_deleting_a_committed_file(
    api, monkeypatch
):
    key = api.store.create("Folder")["id"]
    path = PROJECTS + "/" + key + "/files?role=policy"
    headers = {
        "content-type": "application/pdf",
        "x-readily-file": "policy.pdf",
        "x-readily-upload": "a" * 32,
    }
    raw = b"%PDF-1.7\n" + POLICY.encode()
    transact = cloud_store.transact

    def lost_response(db, register):
        transact(db, register)
        raise TimeoutError

    monkeypatch.setattr(cloud_store, "transact", lost_response)
    with pytest.raises(TimeoutError):
        await api.client.put(path, headers=headers, content=raw)
    original = api.store.bucket.copy()
    assert len(original) == 1
    monkeypatch.setattr(cloud_store, "transact", transact)
    assert (await api.client.put(path, headers=headers, content=raw)).status_code == 201
    assert (
        len(api.store.files(key)) == api.store.ref(key).get().to_dict()["state"]["documents"] == 1
    )
    for change in ({"x-readily-file": "other.pdf"}, {"x-readily-upload": "b" * 32}):
        assert (
            await api.client.put(path, headers={**headers, **change}, content=raw)
        ).status_code == 409
    assert api.store.bucket == original


async def test_upload_cleanup_preserves_the_successful_object_until_discard(api):
    client = api.client
    created = await client.post(PROJECTS, json={"name": "Draft"})
    url = PROJECTS + "/" + created.json()["id"]
    assert (await upload(client, url, "policy", POLICY)).status_code == 201
    uploaded = api.store.bucket.copy()
    assert len(uploaded) == 1
    assert (await upload(client, url, "policy", POLICY)).status_code == 409
    assert api.store.bucket == uploaded
    assert (await client.post(url + "/start")).status_code == 400
    assert not api.jobs
    assert (await client.delete(url)).status_code == 204
    assert not api.store.bucket and not api.store.db.records


async def test_tls_origin_and_loopback_preview_are_scoped_to_their_actual_hosts(api, monkeypatch):
    monkeypatch.setenv("READILY_PROXY_PORT", "8060")
    for origin in ("http://127.0.0.1:8060", "https://review.example.org"):
        headers = {
            "origin": origin,
            "host": "review.example.org",
            "x-forwarded-proto": "https",
            "sec-fetch-site": "same-origin",
        }
        assert (await api.client.get(PROJECTS, headers=headers)).status_code == 200
        for bad in (
            {"origin": "https://other.example.org"},
            {"sec-fetch-site": "cross-site"},
            {"origin": "http://127.0.0.1:8061"},
        ):
            assert (await api.client.get(PROJECTS, headers={**headers, **bad})).status_code == 403


async def test_inventory_tracks_pending_and_indexed_files_without_exposing_storage(api):
    key, url = await submit(api)
    pending = (await api.client.get(url + "/files")).json()["files"]
    assert len(pending) == 3
    assert all(f["eligible"] is None and f["uploadedAt"].endswith("+00:00") for f in pending)
    cloud_worker.run(api.store, key)
    rows = (await api.client.get(url + "/files")).json()["files"]
    assert {f["role"] for f in rows} == {"policy", "guide", "form"}
    assert {f["id"]: f["uploadedAt"] for f in rows} == {f["id"]: f["uploadedAt"] for f in pending}
    for row in rows:
        assert row["name"] == row["role"] + ".pdf" and row["totalPages"] == 1
        assert row["eligible"] and not row["restricted"]
        assert "blob" not in row and "sha" not in row
        pdf = await api.client.get(f"{url}/files/{row['id']}")
        assert pdf.status_code == 200 and len(pdf.content) == row["size"]
    assert (await api.client.get(PROJECTS + "/" + "0" * 32 + "/files")).status_code == 404


async def test_legacy_cloud_inventory_uses_server_creation_time(api, monkeypatch):
    key, url = await submit(api)
    cloud_worker.run(api.store, key)
    with api.store.index(key) as folder, cloud_store.connect(folder) as db:
        db.execute("ALTER TABLE files DROP COLUMN uploaded_at")
    files = api.store.ref(key).collection("files")
    for snapshot in files.stream():
        data = snapshot.to_dict()
        del data["uploadedAt"]
        snapshot.reference.set(data)
    created = datetime(2026, 1, 1, 9, 45, tzinfo=timezone.utc)
    stream = type(files).stream

    def legacy(ref):
        for snapshot in stream(ref):
            snapshot.create_time = created
            yield snapshot

    monkeypatch.setattr(type(files), "stream", legacy)
    rows = (await api.client.get(url + "/files")).json()["files"]
    assert len(rows) == 3 and all(f["uploadedAt"] == created.isoformat() for f in rows)


async def test_cloud_worker_publishes_ordered_items_and_exact_quotes(api):
    client = api.client
    key, url = await submit(api)
    await client.post(url + "/start")
    assert api.jobs == [key]
    assert (await upload(client, url, "policy", "Late addition")).status_code == 409
    assert (await client.post(url + "/search", json={"q": "appeal"})).status_code == 409
    cloud_worker.run(api.store, key)
    cloud_worker.run(api.store, key)  # Re-delivery must not republish immutable objects.
    view = (await client.get(url)).json()
    assert view["project"]["status"] == "complete" and view["cursor"] == 3
    assert view["base"]["snapshot"] == key
    assert [item["number"] for item in view["forms"]] == [1, 2]
    assert view["forms"][0]["evidence"] and view["guideReviews"][0]["evidence"]
    for item in view["forms"] + view["guideReviews"]:
        for cite in item["source"] + item["evidence"]:
            page = (
                await client.get(f"{url}/documents/{cite['document']}/pages/{cite['page']}")
            ).json()
            assert page["snapshot"] == key
            assert page["text"][cite["start"] : cite["end"]] == cite["quote"]
    assert (await client.post(url + "/search", json={"q": "appeal"})).json()["hits"]
    assert (await client.get(url + "?after=4")).status_code == 400
    events = await client.get(url + "/events?after=2")
    update = json.loads(events.text.removeprefix("data: "))
    assert update["forms"] == view["forms"][1:] and "base" not in update


async def test_related_pages_are_scoped_deduplicated_and_excluded(api):
    first, url = await submit(api)
    other, second = await submit(api, "Staff must notify drivers of road closures.")
    for key in (first, other):
        cloud_worker.run(api.store, key)

    async def lookup(base, ids):
        return await api.client.post(base + "/related", json={"q": "appeal", "exclude": ids})

    leads = (await lookup(url, [])).json()["hits"]
    assert leads and all(hit["role"] == "lead" for hit in leads)
    assert len({e["id"] for e in leads}) == len(leads)
    assert not (await lookup(second, [])).json()["hits"]
    ids = [e["id"] for e in leads]
    assert not (await lookup(url, ids)).json()["hits"]
    assert (await lookup(url, ["bad-id"])).status_code == 400
    assert (await lookup(url, ids * 51)).status_code == 400


async def test_analyst_search_keeps_distinct_matches_on_a_cited_page(api):
    first = "Record every appeal request immediately."
    second = "An appeal may be delayed unless urgent."
    policy = f"{first} A different task. {second}"
    key, url = await submit(api, policy)
    cloud_worker.run(api.store, key)
    query = {"q": "appeal request"}
    manual = (await api.client.post(url + "/search", json=query)).json()["hits"]
    assert [e["quote"] for e in manual] == [first, second]
    doc = manual[0]["document"]

    async def related(*ids):
        r = await api.client.post(url + "/related", json=dict(query, exclude=list(ids)))
        return [e["quote"] for e in r.json()["hits"]]

    assert await related(manual[0]["id"]) == [second]
    assert await related(f"{doc}.1.0.8") == [first, second]
    assert await related(f"{doc}.1.0.8", f"{doc}.1.8.{len(first) + 1}") == [second]
    assert await related(f"{doc}.1.0.{len(policy)}") == []


async def test_analyst_search_reserves_room_for_multiple_documents_and_bounds_results(api):
    key = (await api.client.post(PROJECTS, json={"name": "Review"})).json()["id"]
    url = PROJECTS + "/" + key
    for role, text in [
        ("policy", " ".join(f"Review appeal number {i}." for i in range(14))),
        ("policy", "An appeal may be urgent."),
        ("form", FORM),
    ]:
        assert (await upload(api.client, url, role, text)).status_code == 201
    await api.client.post(url + "/start")
    cloud_worker.run(api.store, key)
    for path, count in (("/search", 8), ("/related", 10)):
        response = await api.client.post(url + path, json={"q": "appeal", "exclude": []})
        hits = response.json()["hits"]
        assert len(hits) == len({h["id"] for h in hits}) == count
        assert len({h["document"] for h in hits[:2]}) == 2


async def test_reviewer_can_promote_repeated_source_and_save_an_original_or_new_selection(api):
    client = api.client
    key = (await client.post(PROJECTS, json={"name": "Review"})).json()["id"]
    url = PROJECTS + "/" + key
    phrase = "Plans should record appeals within five working days."
    guide = phrase + "\n\n" + phrase
    form = (
        "1. Does the plan record each appeal?\n2. Do staff record appeals within five working days?"
    )
    for role, text in (("policy", POLICY), ("form", form), ("guide", guide)):
        assert (await upload(client, url, role, text)).status_code == 201
    body = {"block": 1, "text": "Staff must record each appeal within five working days."}
    endpoint = url + "/obligations"
    assert (await client.post(endpoint, json=body)).status_code == 409
    await client.post(url + "/start")
    cloud_worker.run(api.store, key)
    before = (await client.get(url)).json()
    assert before["cursor"] == 2
    assert (await client.get(url + "/drafts")).json()["counts"] == {"forms": 2, "guides": 0}
    assert (await client.post(endpoint, json=body)).json() == {"number": 1}
    assert (await client.post(endpoint, json=body)).json() == {"number": 1}
    assert (await client.post(endpoint, json=dict(body, text="Competing edit"))).status_code == 409
    assert (await client.post(endpoint, json=dict(body, block=99))).status_code == 404
    assert (await client.post(endpoint, json=dict(body, block=True))).status_code == 400
    after = (await client.get(url)).json()
    assert after["cursor"] == 3 and before["forms"] == after["forms"]
    assert after["project"]["manualGuides"] == 1
    snapshot = (await client.get(url + "/drafts")).json()
    assert snapshot["counts"] == {"forms": 2, "guides": 1} and snapshot["drafts"] == {}
    assert [row["numbers"] for row in after["base"]["guide"]["ledger"]] == [[], [1]]
    row = after["guideReviews"][0]
    assert row["source"][0]["start"] == guide.rindex(phrase)
    assert row["source"][0]["quote"] == phrase and row["question"] == body["text"]
    assert row["addedByReviewer"] and row["evidence"]
    assert not row.get("analysis") and "Wording search only" in row["warnings"][0]
    for name, item in [("guide-1", row), ("form-2", after["forms"][1])]:
        assert item["evidence"]
        value = json.dumps(
            dict(
                decision="",
                note="",
                updated="2026-01-01T00:00:00.000Z",
                selected=[item["evidence"][0]["id"]],
            )
        )
        assert (
            await client.put(url + "/drafts/" + name, json={"revision": 0, "raw": value})
        ).status_code == 200


async def test_diagnostics_are_separate_from_normal_row_data(api, monkeypatch):
    key, url = await submit(api)
    publish = cloud_store.Publisher.item_ready
    trace = {"version": 2, "rejected": ["concern_id"], "selected": []}

    def traced(self, state, kind, item):
        publish(self, state, kind, dict(item, analysis=dict(trace=trace, status="partial")))

    monkeypatch.setattr(cloud_store.Publisher, "item_ready", traced)
    cloud_worker.run(api.store, key)
    assert "trace" not in (await api.client.get(url)).json()["forms"][0]["analysis"]
    assert (await api.client.get(url + "/traces/form/1")).json() == trace
    assert (await api.client.get(url + "/traces/guide/1")).json() == trace
    monkeypatch.setenv("READILY_ACCESS", "shared")
    app = FastAPI()
    app.include_router(cloud_app.router(api.store))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        assert (await client.get(url + "/traces/form/1")).status_code == 404
    shared, route = await submit(api)
    cloud_worker.run(api.store, shared)
    assert "trace" not in (await api.client.get(route)).json()["forms"][0]["analysis"]
    assert (await api.client.get(route + "/traces/form/1")).status_code == 404


async def test_draft_revisions_and_project_isolation(api):
    client = api.client
    key, url = await submit(api)
    other, second = await submit(api, POLICY.replace("appeal", "grievance"))
    for project in (key, other):
        cloud_worker.run(api.store, project)
    doc = (await client.get(url)).json()["forms"][0]["evidence"][0]["document"]
    assert (await client.get(f"{url}/documents/{doc}/pdf")).content.endswith(POLICY.encode())
    assert (await client.get(f"{second}/documents/{doc}/pdf")).status_code == 404
    assert (await client.get(f"{second}/documents/{doc}/pages/1")).status_code == 404
    path = url + "/drafts/form-1"
    raw = json.dumps(
        dict(
            decision="Partial", note="Check timing", selected=[], updated="2026-12-15T11:32:00.000Z"
        )
    )
    draft = {"revision": 0, "raw": raw}
    for invalid in (
        raw.replace("[]", "[null]"),
        raw.replace("[]", '["made up"]'),
        raw.replace("2026-", "x-"),
    ):
        assert (await client.put(path, json={"revision": 0, "raw": invalid})).status_code == 400
    assert (
        await client.put(path, json=draft, headers={"Origin": "https://external.invalid"})
    ).status_code == 403
    first = (await client.put(path, json=draft)).json()
    assert first == dict(revision=1, raw=raw)
    assert (await client.put(path, json=draft)).status_code == 409
    assert (await client.put(path, json=first)).json()["revision"] == 2
    assert (await client.put(url + "/drafts/guide-1", json=draft)).status_code == 400
    assert (await client.put(url + "/drafts/form-3", json=draft)).status_code == 404
    assert (await client.get(url + "/drafts")).json()["drafts"]["form-1"]["revision"] == 2
    assert (await client.get(second + "/drafts")).json()["drafts"] == {}


async def test_interruption_preserves_only_the_published_cursor(api, monkeypatch):
    key, url = await submit(api)
    original = cloud_store.Publisher.item_ready

    def fail_second(publisher, state, kind, item):
        if state["forms"] + state["guides"] == 2:
            raise OSError("internal error details")
        original(publisher, state, kind, item)

    monkeypatch.setattr(cloud_store.Publisher, "item_ready", fail_second)
    with pytest.raises(SystemExit):
        cloud_worker.run(api.store, key)
    view = (await api.client.get(url)).json()
    assert view["project"]["status"] == "failed" and "internal" not in view["project"]["error"]
    assert view["cursor"] == len(view["forms"]) == 1 and not view["guideReviews"]
    api.store.bucket[key + "/index.sqlite"] = b"corrupt"
    assert (await api.client.post(url + "/search", json={"q": "appeal"})).status_code == 409


async def test_draft_choices_are_bound_to_the_published_item_and_index(api):
    key, url = await submit(api)
    other, second = await submit(api, POLICY.replace("appeal", "grievance"))
    for project in (key, other):
        cloud_worker.run(api.store, project)
    item = (await api.client.get(url)).json()["forms"][0]
    passage = item["evidence"][0]
    doc = passage["document"]

    async def save(project, row, choices, revision=0):
        raw = json.dumps(
            dict(decision="", note="Verify", selected=choices, updated="2026-12-15T11:32:00.000Z")
        )
        return await api.client.put(
            f"{project}/drafts/{row}", json={"revision": revision, "raw": raw}
        )

    assert (await save(url, "form-1", [passage["id"]])).status_code == 200
    assert (await save(url, "guide-1", [passage["id"]])).status_code == 200
    assert (await save(url, "form-2", [passage["id"]])).status_code == 400
    assert (await save(second, "form-1", [passage["id"]])).status_code == 400
    assert (await save(url, "form-2", [])).status_code == 200
    assert not api.store.cache  # Suggested passages and notes do not load a full policy index.

    lead = {**passage, "role": "lead", "checks": [], "start": 0, "end": 6, "id": f"{doc}.1.0.6"}
    del lead["quote"]
    for changes in (
        {"title": "Another title"},
        {"total_pages": 2},
        {"revised": "2026-01-01"},
        {"end": 9999, "id": f"{doc}.1.0.9999"},
        {"end": 0, "id": f"{doc}.1.0.0"},
        {"start": "0"},
        {"page": 2, "id": f"{doc}.2.0.6"},
    ):
        assert (await save(url, "form-1", [{**lead, **changes}], 1)).status_code == 400
    assert (await save(second, "form-1", [lead])).status_code == 400
    result = await save(url, "form-1", [passage["id"], lead], 1)
    assert result.json()["revision"] == 2
    saved = (await api.client.get(url + "/drafts")).json()["drafts"]["form-1"]
    assert saved == result.json()
    assert (await api.client.get(second + "/drafts")).json()["drafts"] == {}


@pytest.mark.parametrize("access", ["private", "shared"])
async def test_openai_requires_explicit_assisted_opt_in(api, monkeypatch, access):
    monkeypatch.setenv("READILY_ACCESS", access)
    monkeypatch.setenv("READILY_AI_TOTAL", "0.25")
    monkeypatch.setenv("READILY_AI_LIMIT", "0.20")
    monkeypatch.setenv("READILY_OPENAI", "1")
    app = FastAPI()
    app.include_router(cloud_app.router(api.store, submit=api.jobs.append))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        listing = (await client.get(PROJECTS)).json()
        assert listing["openaiAvailable"] is True and listing["aiRemaining"] == 0.25
        body = {"name": "Review", "openai": True}
        result = await client.post(PROJECTS + "?openai=true", json=body)
        assert result.status_code == 400 and not api.store.projects.stream()
        for params, assisted, openai in (
            ("", False, False),
            ("?assisted=true", True, False),
            ("?assisted=true&openai=true", True, True),
        ):
            result = await client.post(PROJECTS + params, json=body)
            assert result.status_code == 201
            state = result.json()
            assert state["assisted"] is assisted and state["openai"] is openai
            assert api.store.ref(state["id"]).get().to_dict()["state"] == state
        assert api.store.allowance(state["id"]) == 0.20
        assert (await client.get(PROJECTS)).json()["aiRemaining"] == 0.05
        result = await client.post(PROJECTS + "?assisted=true&openai=true", json=body)
        assert result.status_code == 409
        api.store.db.collection("meter").document("inference").set({"used": 250_000})
        assert (await client.get(PROJECTS)).json()["aiRemaining"] == 0


@pytest.mark.parametrize("flag,limit", [("0", "1"), ("true", "1"), ("1", "0")])
async def test_reject_disabled_openai_instead_of_silently_switching(api, monkeypatch, flag, limit):
    monkeypatch.setenv("READILY_OPENAI", flag)
    monkeypatch.setenv("READILY_AI_LIMIT", limit)
    monkeypatch.delenv("READILY_AI_TOTAL", raising=False)
    app = FastAPI()
    app.include_router(cloud_app.router(api.store, submit=api.jobs.append))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        listing = (await client.get(PROJECTS)).json()
        assert listing["openaiAvailable"] is False and "aiRemaining" not in listing
        result = await client.post(PROJECTS + "?assisted=true&openai=true", json={"name": "Review"})
        assert result.status_code == 400 and not api.store.projects.stream()


async def test_unavailable_meter_does_not_report_funds(api, monkeypatch):
    monkeypatch.setenv("READILY_AI_TOTAL", "1")
    store = api.store
    meter = store.db.collection("meter").document("inference")
    for data in ({}, {"used": -1}, {"used": "0"}):
        meter.set(data)
        assert store.ai_remaining() is None

    def unavailable(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(type(meter), "get", unavailable)
    assert store.ai_remaining() is None


async def test_usage_reservations_share_one_meter_across_projects(api, monkeypatch):
    monkeypatch.setenv("READILY_AI_TOTAL", "0.25")
    monkeypatch.setenv("READILY_AI_LIMIT", "0.20")
    store = api.store
    first, second, third = [
        store.create(name, True, openai=name == "A")["id"] for name in ("A", "B", "C")
    ]
    assert store.allowance(first) == 0.20
    assert store.allowance(first) == 0
    assert store.allowance(second) == 0.05
    assert store.allowance(third) == 0
    assert store.ai_remaining() == 0
    store.allowance(first, 10_000.2)  # Round spend up to a whole microdollar.
    store.allowance(first, 0)  # Repeated cleanup must not refund another project's hold.
    assert store.ai_remaining() == 0.189999
    assert store.allowance(third) == 0.189999
    assert store.ref(second).get().to_dict()["hold"] == 50_000
    assert store.ref(first).get().to_dict()["charged"] == 10_001


async def test_unavailable_provider_keeps_items_without_substituting_keyword_results(
    api, monkeypatch
):
    from readily import vertex

    monkeypatch.setenv("READILY_AI_TOTAL", "1")
    monkeypatch.setenv("READILY_AI_LIMIT", "1")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test")
    review = vertex.VertexReview

    def offline(project, dollars):
        transport = httpx.MockTransport(lambda _: httpx.Response(400))
        return review(
            project, dollars, token=lambda: "offline", client=httpx.Client(transport=transport)
        )

    monkeypatch.setattr(vertex, "VertexReview", offline)
    key, url = await submit(api)
    api.store.ref(key).update({"state.assisted": True})
    cloud_worker.run(api.store, key)
    view = (await api.client.get(url)).json()
    assert view["project"]["status"] == "complete" and view["cursor"] == 3
    assert view["project"]["mode"] == "AI-assisted review"
    assert view["forms"][0]["analysis"]["status"] == "unavailable"
    assert not view["forms"][0]["evidence"]
    assert view["project"]["unavailableItems"] == 3


async def test_exhausted_capped_workspace_never_downgrades_to_text(api, monkeypatch):
    from readily import vertex

    monkeypatch.setattr(vertex, "VertexReview", lambda *_: pytest.fail("Unexpected AI access"))
    monkeypatch.setenv("READILY_AI_TOTAL", "0")
    monkeypatch.setenv("READILY_AI_LIMIT", "1")
    key, url = await submit(api)
    api.store.ref(key).update({"state.assisted": True})
    cloud_worker.run(api.store, key)
    view = (await api.client.get(url)).json()
    assert view["project"]["status"] == "failed" and view["cursor"] == 0
    assert "unavailable" in view["project"]["error"]


async def test_shared_application_requires_password_and_pins_assistance_at_creation(
    api, monkeypatch
):
    monkeypatch.chdir(api.root)
    dist = Path("web/dist")
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("Workspace UI")
    password = token_urlsafe(24)
    monkeypatch.setattr(cloud_app, "clients", lambda: api.store)
    monkeypatch.setenv("READILY_ACCESS", "shared")
    monkeypatch.setenv("READILY_DATABASE", "readily-shared")
    monkeypatch.setenv("K_SERVICE", "readily-shared")
    monkeypatch.setenv("READILY_AI_LIMIT", "0")
    monkeypatch.setenv("READILY_GATE", gate.make_secret(password))
    origin = "https://workspace.test"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=cloud_app.application()),
        base_url=origin,
        headers={"origin": origin, "x-forwarded-proto": "https"},
    ) as client:
        assert "Workspace UI" not in (await client.get("/")).text
        assert (await client.get(PROJECTS)).status_code == 401
        assert (await client.delete(PROJECTS + "/" + "a" * 32 + "/permanent")).status_code == 401
        assert (await client.post(PROJECTS, json={"name": "Draft"})).status_code == 401
        assert (await client.post("/auth/login", data={"password": password})).status_code == 303
        assert (await client.get("/")).text == "Workspace UI"
        listing = (await client.get(PROJECTS)).json()
        assert listing["shared"] and listing["aiLimit"] == 0
        blocked = await client.post(
            PROJECTS + "?assisted=true&aiUncapped=true", json={"name": "Review"}
        )
        assert blocked.status_code == 409
        result = await client.post(PROJECTS, json={"name": "Review"})
        assert result.json()["assisted"] is False
        assert (await client.post("/auth/logout")).status_code == 303
        assert (await client.get(PROJECTS)).status_code == 401

    key = result.json()["id"]
    url = f"{PROJECTS}/{key}"
    for role, text in (("policy", POLICY), ("form", FORM)):
        assert (await upload(api.client, url, role, text)).status_code == 201
    started = await api.client.post(url + "/start?assisted=true&openai=true")
    assert started.json()["assisted"] is False and started.json()["openai"] is False
    monkeypatch.setenv("READILY_DATABASE", "readily")
    with pytest.raises(RuntimeError):
        cloud_app.application()

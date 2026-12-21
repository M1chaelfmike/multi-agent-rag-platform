"""Isolated S6 engineering evidence. Registry records below are synthetic, never real verification."""
import asyncio
import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
from types import SimpleNamespace
from uuid import UUID, uuid4
from zipfile import ZipFile

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.db.bootstrap_runtime import bootstrap_store
from app.repositories.knowledge import allow
from app.schemas.providers import ProviderDraft
from app.services import model_directory as directory, provider_configuration as providers, version_worker as stage
from app.services.dynamic_configuration import DynamicConfiguration
from app.services.model_registry import vision_probe_image
from app.services.processing_worker import Worker
from app.services.version_vision import Vision, VisionOptions
from tests.test_v5_assets import integration, store
from tests.test_v5_knowledge import kb_manager, blocked
from tests.test_v5_processing import example, queue, sql, state, cancel, expire


def bundle(images):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        source = "# source\n"
        for i, image in enumerate(images):
            z.writestr(f"p/img/{i}.png", image)
            source += f"![alt{i}](img/{i}.png)\n"
        if images:
            source += "again ![alias](img/0.png)\n"
        z.writestr("p/raw.md", source + "end\n")
        z.writestr("p/raw_middle.json", '{"pdf_info":[]}')
        z.writestr("p/raw_content_list.json", "[]")
    return buf.getvalue()


async def provider(c, enabled=True):
    current = await c.config.read("provider.local")
    command = ProviderDraft(expected_revision=current["revision"],
        settings=dict(endpoint="https://10.23.42.53:8443/v1", enabled=enabled, timeout_seconds=3),
        credentials=dict(api_key=dict(action="REPLACE", value=uuid4().hex)))

    async def policy(conn, settings, *args):
        providers.parse_candidate("local", settings)

    await c.config.save("provider.local", command, "s6", policy=policy)


async def registry(c, revision="fixture-v1", *, vision=True):
    meta = dict(input_modalities=["text", "image"] if vision else ["text"])
    if revision:
        meta["model_revision"] = revision
    async with c.factory.begin() as db:
        settings = await c.vision.settings(db, "local")
        model = directory.to_model(settings, dict(id=c.mid, provider_id="local", api_model_name=c.name_id,
                                                capability="vlm_caption", model_metadata=meta))
        evidence = directory.capability_verification_digest(model)
        meta["capability_verification"] = dict(method="vlm_caption_probe", probe_version="vlm_caption_v2",
            checked_at="synthetic", request_count=1, digest=evidence, success_digest=evidence,
            success_transport_digest=directory.verification_transport_digest(model))
        args = dict(id=c.mid, name=c.name_id, policy=directory.policy_digest(model), meta=json.dumps(meta))
        if await db.scalar(text("SELECT 1 FROM model_registry WHERE id=:id"), args):
            await db.execute(text("""UPDATE model_registry SET model_metadata=cast(:meta AS jsonb),
                             row_version=row_version+1 WHERE id=:id"""), args)
        else:
            await db.execute(text("""INSERT INTO model_registry(id,provider_id,api_model_name,display_name,
                capability,origin,enabled,verification_status,verified_at,verified_policy,model_metadata)
                VALUES(:id,'local',:name,'S6 Synthetic','vlm_caption','user',true,'verified',now(),:policy,
                cast(:meta AS jsonb))"""), args)
        if revision and vision:
            frozen, current, _ = await c.vision.resolve(db, VisionOptions())
            c.provider_rev = current.provider_revision
            c.vision.grants.add(c.vision.grant_key(UUID(c.uid), UUID(c.doc), c.binding.service,
                                                  frozen["model"], c.provider_rev))


@asynccontextmanager
async def scenario(factory, store, monkeypatch, count=2):
    assert os.getenv("CDP_S12_TEST_DATABASE") == "cdp_v5_s6_check"
    assert bootstrap_store().root.parent.name == "s6-validation"
    assert ".v5-dev-data" not in store.root.parts
    async with example(factory, store, confidential=False) as c:
        identity = await sql(c, "SELECT current_database(),current_user")
        assert tuple(identity) == ("cdp_v5_s6_check", "cdp_v5_app")
        c.config = DynamicConfiguration(SimpleNamespace(engine=factory.kw["bind"]), bootstrap_store())
        monkeypatch.setattr(providers, "get_dynamic_configuration", lambda: c.config)
        c.mid = uuid4()
        c.name_id = "fixture-" + c.mid.hex
        c.vision = Vision(c.mid, set())
        c.http._transport.app.state.version_vision = c.vision
        c.worker.vision = c.vision
        c.worker.timeout = 14
        c.url = c.path.removesuffix("/runs") + "/versions"
        c.requests, c.fault = [], None
        # Deterministic local PNG generator. No capability probe is executed.
        colors = iter(range(count))
        with monkeypatch.context() as color:
            color.setattr("app.services.model_registry.secrets.choice", lambda choices: choices[next(colors)])
            c.images = [base64.b64decode(vision_probe_image()[1].split(",")[1]) for _ in range(count)]
        c.mock.raw = bundle(c.images)

        async def wire(transport, request):
            assert request.url.host == "10.23.42.53" and request.url.path == "/v1/chat/completions"
            assert request.method == "POST" and request.headers["Authorization"].startswith("Bearer ")
            payload = json.loads(request.content)
            assert payload["model"] == c.name_id and not payload["stream"] and "tools" not in payload
            c.requests.append(payload)
            if c.fault:
                result = await c.fault()
                if result is not None:
                    return result
            message = dict(role="assistant", content="Figure " + str(len(c.requests)))
            return httpx.Response(200, json=dict(model=c.name_id, choices=[dict(finish_reason="stop", message=message)]))

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", wire)
        monkeypatch.setenv("CDP_SETTINGS_PROBE_ALLOWED_HOSTS", "10.23.42.53:8443")
        monkeypatch.setenv("CDP_PROVIDER_LOCAL_NETWORKS", "10.23.42.53/32")
        from app.services.provider_transport import authorize
        from app.schemas.dynamic_configuration import ConfigurationError
        for endpoint in ("https://10.23.42.54:8443/v1", "https://10.23.42.53:9443/v1"):
            with pytest.raises(ConfigurationError) as denied:
                authorize("local", httpx.URL(endpoint))
            assert str(denied.value) == "PROVIDER_TARGET_DENIED" and denied.value.status == 422
        await provider(c)
        await registry(c)
        async with factory.begin() as db:
            await allow(db, c.binding.service, UUID(c.uid), {"history", "preview", "select"}, doc_id=UUID(c.doc))
        rid = await queue(c)
        assert await c.worker.run_once()
        c.parse = (await state(c, rid)).display
        yield c
        assert c.mock.calls == getattr(c, "expected_parses", 1)


async def status(c, rid):
    return await sql(c, """SELECT r.run_id,r.run_state,r.snapshot,r.completed_mask,d.display_version_id AS display,
        d.retrieval_version_id AS retrieval,d.candidate_version_id AS candidate,v.version_id,v.markdown_id,
        s.winner_id,s.state AS stage, (SELECT count(*) FROM pins WHERE run_id=r.run_id AND released_at IS NULL) AS pins
        FROM v5_runs r JOIN kb_documents d ON d.kb_document_id=r.doc_id JOIN v5_stages s USING(run_id)
        LEFT JOIN v5_versions v USING(run_id) WHERE r.run_id=:id""", id=rid)


async def read(c, vid):
    response = await c.http.get(f"{c.url}/{vid}")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store", response.status_code
    return response.json()


async def revoke_permission(c, action):
    # A manager inherits the action, so revoke the direct allow and deny inheritance.
    result = await sql(c, """WITH retired AS (
        UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
        WHERE doc_id=:d AND grantee_id=:u AND action=:action AND effect='allow' AND revoked_at IS NULL
        RETURNING grantee_id, doc_id, action)
        INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
        SELECT gen_random_uuid(),grantee_id,doc_id,action,'deny' FROM retired RETURNING action""",
        d=UUID(c.doc), u=UUID(c.uid), action=action)
    assert result.action == action


async def make(c, key="first", **params):
    rid = await queue(c, key, target=2, **params)
    assert (await status(c, rid)).pins >= 2
    assert await c.worker.run_once()
    record = await status(c, rid)
    assert record.run_state == "succeeded" and not record.pins and record.winner_id and record.completed_mask == 3
    assert not record.retrieval
    return record, await read(c, record.version_id)


@integration
async def test_core_initial_partial_force_and_reuse(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch) as c:
        first, a = await make(c, mode="advance")
        assert first.display == first.version_id and not first.candidate and not a["parent_markdown"]
        assert len(c.requests) == 2 and a["images"][0] == a["images"][2]
        assert a["markdown"].startswith("# source\n![alt0](img/0.png)") and a["markdown"].endswith("end\n")
        assert (await sql(c, """SELECT count(*) FROM pins WHERE version_id=:v AND released_at IS NULL""",
                          v=first.version_id))[0] == 7
        first_id, second_id = [i["image_id"] for i in a["images"][:2]]
        second, b = await make(c, "one", mode="vlm", image_ids=[second_id, second_id], force=True)
        assert len(c.requests) == 3 and len(second.snapshot["slots"]) == 1
        assert base64.b64decode(c.requests[-1]["messages"][0]["content"][1]["image_url"]["url"].split(",")[1]) == c.images[1]
        assert b["parent_markdown"] == a["markdown_id"] and a["images"][0] == b["images"][0]
        assert a["images"][1]["caption_id"] != b["images"][1]["caption_id"]
        third, d = await make(c, "hit", version_id=str(first.version_id), image_ids=[second_id])
        assert d["images"] == b["images"] and len(c.requests) == 3 and d["markdown_id"] != b["markdown_id"]
        assert (await sql(c, """SELECT count(*) FROM v5_stage_artifacts e JOIN v5_stages s USING(stage_id)
            WHERE s.run_id=:r AND e.direction='reuse' AND e.slot LIKE 'caption/%'""", r=third.run_id))[0] == 2
        _, e = await make(c, "both", image_ids=[second_id, first_id], force=True)
        assert len(c.requests) == 5 and all(x != y for x, y in zip(e["images"], b["images"]))
        old = await read(c, first.version_id)
        assert old["images"] == a["images"] and old["markdown"] == a["markdown"] and old["state"] == "history"
        await queue(c, "invalid", target=2, image_ids=[str(uuid4())], status=404)
        for table in ("v5_captions", "v5_markdown_versions", "v5_artifact_inputs"):
            with pytest.raises(DBAPIError) as error:
                await sql(c, f"UPDATE {table} SET doc_id=doc_id WHERE false")
            assert error.value.orig.sqlstate == "42501"


@integration
async def test_core_empty_and_missing_revision(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch, count=0) as c:
        await registry(c, None)
        await queue(c, "missing", target=2, status=503)
        await registry(c)
        c.vision.grants.clear()
        first, doc = await make(c)
        assert not doc["images"] and not c.requests and doc["markdown"] == "# source\nend\n"
        assert not first.candidate and first.display == first.version_id
        assert (await sql(c, "SELECT count(*) FROM v5_captions WHERE doc_id=:d", d=UUID(c.doc)))[0] == 0
        assert (await sql(c, """SELECT count(*) FROM v5_markdown_versions m JOIN v5_artifact_inputs i
            ON i.child_id=m.caption_set_id AND i.parent_id=m.parse_id AND i.role='parse'
            WHERE m.artifact_id=:id""", id=first.markdown_id))[0] == 1


@integration
async def test_revision_prompt_snapshot_and_dispatch(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch, 1) as c:
        await registry(c, None)
        await queue(c, "no-version", target=2, status=503)
        await registry(c, vision=False)
        await queue(c, "no-vision", target=2, status=503)
        await registry(c)
        with monkeypatch.context() as patch:
            patch.setenv("CDP_SETTINGS_PROBE_ALLOWED_HOSTS", "")
            await queue(c, "bad-target", target=2, status=503)
        await provider(c, enabled=False)
        await queue(c, "disabled", target=2, status=503)
        await provider(c)
        await queue(c, "rotated", target=2, status=503)
        await registry(c)
        rid = await queue(c, "pending", target=2)
        await registry(c, "fixture-v2")
        assert not await c.worker.run_once() and not c.requests
        assert (await status(c, rid)).display == c.parse
        a, first = await make(c)
        await registry(c, "fixture-v3")
        b, second = await make(c, "revision")
        assert a.snapshot["vision"]["model"]["revision"] == "fixture-v2"
        assert b.snapshot["vision"]["model"]["revision"] == "fixture-v3"
        assert first["images"][0]["caption_id"] != second["images"][0]["caption_id"]
        rid = await queue(c, "params", target=2, vision={"language": "en", "max_tokens": 321})
        pinned = (await status(c, rid)).snapshot["vision"]
        assert await queue(c, "params", target=2, vision={"language": "en", "max_tokens": 321}) == rid
        await queue(c, "params", target=2, vision={"language": "zh", "max_tokens": 321}, status=409)
        response = await c.http.patch(c.kb, json={"rev": 0, "settings": {"vision": {"language": "zh"}}})
        assert response.status_code == 200
        assert await c.worker.run_once()
        request = c.requests[-1]
        assert {k: v for k, v in request.items() if k != "messages"} == pinned["options"]["wire"]
        assert request["max_tokens"] == 321 and len(c.requests) == 3
        assert "English" in request["messages"][0]["content"][0]["text"]
        assert "api_key" not in json.dumps(pinned) and "endpoint" not in pinned["model"]
        assert (await read(c, a.version_id))["images"] == first["images"]


@integration
async def test_other_actor_document_and_hidden_versions(factory, store, monkeypatch):
    from tests.test_v5_knowledge import library, member, attach, document
    from tests.test_v5_authorization import policy, change
    from tests.test_v5_processing import grant
    async with scenario(factory, store, monkeypatch, 1) as c, kb_manager(factory, store) as (other, uid, _):
        a, first = await make(c)
        image = first["images"][0]["image_id"]
        for suffix in ("", "/candidates", f"/{a.version_id}"):
            assert (await other.get(c.url + suffix)).status_code == 404
        await member(c.http, c.kb, uid, actions=["view"])
        rev = (await c.http.get(c.path.removesuffix("/runs"))).json()["rev"]
        rev = await change(c.http, policy("doc", c.doc), uid, rev, "view")
        rev = await change(c.http, policy("doc", c.doc), uid, rev, "process")
        rev = await change(c.http, policy("doc", c.doc), uid, rev, "history", "deny")
        await change(c.http, policy("doc", c.doc), uid, rev, "preview", "deny")
        other._transport.app.state.version_vision = c.vision
        other._transport.app.state.processing_binding = c.binding
        await queue(c, "wrong-user", http=other, target=2, version_id=str(a.version_id), status=404)
        assert (await other.get(c.url)).status_code == 403
        assert (await other.get(c.url + "/candidates")).status_code == 403
        kb = await library(c.http, "second")
        doc = document(await attach(c.http, kb, c.asset, "clone", confidential=False))
        await grant(c, doc=doc)
        path = f"{kb}/documents/{doc}/runs"
        await queue(c, "wrong-document", path=path, target=2, version_id=str(a.version_id), status=404)
        assert (await c.http.get(f"{kb}/documents/{doc}/versions/{a.version_id}")).status_code == 404
        await queue(c, "parse-again", path=path)
        assert await c.worker.run_once()
        c.vision.grants.add(c.vision.grant_key(UUID(c.uid), UUID(doc), c.binding.service,
                                              a.snapshot["vision"]["model"], c.provider_rev))
        rid = await queue(c, "other-doc", path=path, target=2)
        assert await c.worker.run_once() and len(c.requests) == 2
        assert (await status(c, rid)).markdown_id != a.markdown_id
        await queue(c, "foreign-image", path=path, target=2, image_ids=[image], status=404)
        assert c.mock.calls == 2
        c.expected_parses = 2


@integration
async def test_candidates_and_authorized_selection(factory, store, monkeypatch):
    from app.services.asset_storage import Unavailable
    async with scenario(factory, store, monkeypatch, 1) as c:
        old, _ = await make(c)
        # Projection of the post-activation contract only, kept out of the database.
        active = SimpleNamespace(version_id=uuid4(), doc_id=UUID(c.doc), state="published", milestone=4,
                                 parse_id=UUID(old.snapshot["parse_id"]), markdown_id=old.markdown_id,
                                 build_id=uuid4(), embedding_id=uuid4(), index_id=uuid4())
        view = SimpleNamespace(kb_document_id=UUID(c.doc), display_version_id=active.version_id,
                               retrieval_version_id=active.version_id, candidate_version_id=None)
        with pytest.raises(Unavailable):
            stage.transition(view, None, uuid4(), False)
        a, first = await make(c, "candidate1", preview_only=True)
        b, second = await make(c, "candidate2", preview_only=True, force=True)
        assert a.display == b.display == old.version_id and b.candidate == b.version_id
        assert first["state"] == second["state"] == "candidate"
        for selected in (a.version_id, b.version_id):
            result = stage.transition(view, active, selected, False)
            assert result == ("candidate", active.version_id, active.version_id, selected)
            view.candidate_version_id = result[3]
        page = (await c.http.get(c.url + "/candidates")).json()
        assert page["versions"] == [str(b.version_id), str(a.version_id)]
        assert len((await c.http.get(c.url)).json()["versions"]) == 2
        url = f"{c.url}/{a.version_id}/preview"
        assert (await c.http.put(url, json={"rev": page["rev"]})).status_code == 200
        assert (await c.http.put(url, json={"rev": page["rev"]})).status_code == 409
        assert (await status(c, a.run_id)).candidate == a.version_id
        rid = await queue(c, "bad-candidate", target=2, preview_only=True, force=True)
        c.vision.grants.clear()
        assert not await c.worker.run_once()
        after = await status(c, rid)
        assert after.display == old.version_id and after.candidate == a.version_id and not after.retrieval


def test_untrusted_completion_matrix():
    from app.services.version_vision import decode
    model = SimpleNamespace(model="fixture")
    for value in ("", "    ", "a\n# title", "[link](file:///x)", "<img>", "x"*4097, "\u202efoo", {}, None):
        raw = json.dumps(dict(model=model.model, choices=[dict(finish_reason="stop",
            message=dict(role="assistant", content=value))])).encode()
        with pytest.raises(ValueError):
            decode(raw, model)
    for raw in (b"{}", b'{"model":"x","model":"fixture"}', b"not-json", b"[]"):
        with pytest.raises(ValueError):
            decode(raw, model)


@integration
async def test_partial_timeout_invalid_and_storage_preserve(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch) as c:
        old, doc = await make(c)
        async def partial():
            if len(c.requests) == 4:
                return httpx.Response(200, json=dict(model=c.name_id, choices=[dict(finish_reason="stop",
                    message=dict(role="assistant", content="unsafe", tool_calls=[{}]))]))

        async def timeout():
            raise httpx.ReadTimeout("synthetic timeout")

        def fault(*args):
            raise ValueError

        for mode in ("partial", "timeout", "compose", "write"):
            with monkeypatch.context() as patch:
                c.fault = {"partial": partial, "timeout": timeout}.get(mode)
                if mode == "compose":
                    original = stage.repo.compose
                    def merge(source, notes):
                        if notes[0] != "Figure 1":
                            raise ValueError
                        return original(source, notes)
                    patch.setattr(stage.repo, "compose", merge)
                if mode == "write":
                    patch.setattr(c.worker.bundles, "seal", fault)
                key = doc["images"][0]["image_id"]
                rid = await queue(c, mode, target=2, force=True,
                                  **({} if mode == "partial" else {"image_ids": [key]}))
                assert not await c.worker.run_once()
                result = await status(c, rid)
                assert result.run_state == "failed" and not result.pins and result.display == old.version_id
                assert not result.version_id and not result.retrieval and not result.candidate
                if mode == "partial":
                    assert len(c.requests) == 4
                if mode == "timeout":
                    assert len(c.requests) == 6
        assert (await read(c, old.version_id))["markdown"] == doc["markdown"]
        assert (await sql(c, """SELECT count(*) FROM stored_objects o JOIN v5_attempts a USING(attempt_id)
            JOIN v5_runs r USING(run_id) WHERE r.doc_id=:d AND o.state='staged'""", d=UUID(c.doc)))[0] > 0


@integration
async def test_confidential_denial_and_per_send_revalidation(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch) as c:
        path = c.path.removesuffix("/runs")
        async def change(value):
            rev = (await c.http.get(path)).json()["rev"]
            assert (await c.http.patch(path, json=dict(rev=rev, confidential=value))).status_code == 200
        await change(True)
        await queue(c, "private", target=2, status=503)
        await change(False)
        rid = await queue(c, "consent", target=2)
        async def revoke():
            c.vision.grants.clear()
        c.fault = revoke
        assert not await c.worker.run_once() and len(c.requests) == 1
        assert (await status(c, rid)).display == c.parse
        await queue(c, "consent", target=2, status=503)
        await queue(c, "no-consent", target=2, status=503)


@integration
@pytest.mark.parametrize("first", ["publish", "cancel"])
async def test_stage_cancel_order(factory, store, monkeypatch, first):
    from app.services import processing
    async with scenario(factory, store, monkeypatch, 1) as c:
        rid = await queue(c, "race", target=2)
        claim = await c.worker.claim()
        source, snap = await c.worker.heartbeat(claim)
        proof = await asyncio.to_thread(c.worker.originals.verify, source)
        graph, draft = await stage.prepare(c.worker, claim, snap, proof)

        async def publish():
            async with factory.begin() as db:
                await stage.commit(c.worker, db, claim, proof, graph, draft)
            return True

        barrier = asyncio.Barrier(2)
        owner, key = (processing, "stop") if first == "cancel" else (c.worker, "_finish")
        original = getattr(owner, key)

        async def hold(db, *args):
            await original(db, *args)
            await barrier.wait()
            await blocked(db)

        async with asyncio.timeout(12):
            with monkeypatch.context() as patch:
                patch.setattr(owner, key, hold)
                actions = dict(cancel=cancel(c, rid), publish=publish())
                lead = asyncio.create_task(actions.pop(first))
                await barrier.wait()
                follow = asyncio.create_task(actions.popitem()[1])
                if first == "cancel":
                    from app.services.processing_worker import Lost
                    assert (await lead)["cancellation"] == "requested"
                    with pytest.raises(Lost):
                        await follow
                else:
                    assert await lead and (await follow)["state"] == "succeeded"
        if first == "cancel":
            assert not await c.worker.run_once()
            result = await status(c, rid)
            assert result.run_state == "cancelled" and result.display == c.parse and not result.pins
        else:
            result = await status(c, rid)
            assert result.display == result.version_id and result.winner_id == claim.attempt


@integration
@pytest.mark.parametrize("action", ["expire", "supersede", "service", "user", "process"])
async def test_fenced_inference(factory, store, monkeypatch, action):
    async with scenario(factory, store, monkeypatch, 1) as c:
        old, _ = await make(c)
        rid = await queue(c, "stale", target=2, force=True, version_id=str(old.version_id))
        entered, release = asyncio.Event(), asyncio.Event()
        async def slow():
            entered.set()
            await release.wait()
        c.fault = slow
        claim = await c.worker.claim()
        task = asyncio.create_task(c.worker._execute(claim))
        try:
            await asyncio.wait_for(entered.wait(), 6)
            c.fault = None
            if action == "expire":
                await expire(c, claim)
                other = Worker(factory, store, c.pipeline, vision=c.vision, timeout=9)
                assert await other.run_once()
            elif action == "supersede":
                winner, output = await make(c, "newer", version_id=str(old.version_id), force=True)
                assert output["parent_markdown"] == str(old.markdown_id)
            elif action == "process":
                await revoke_permission(c, "process")
                await queue(c, "stale", target=2, force=True, version_id=str(old.version_id), status=403)
            else:
                await sql(c, "UPDATE principals SET status='disabled' WHERE principal_id=:id",
                          id=c.binding.service if action == "service" else UUID(c.uid))
        finally:
            release.set()
            results = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 6)
        from app.services.processing_worker import Lost
        assert isinstance(results[0], Lost)
        if action in ("service", "user", "process"):
            await expire(c, claim)
            assert not await c.worker.run_once()
        result = await status(c, rid)
        assert not result.pins
        if action == "expire":
            assert result.winner_id != claim.attempt and result.run_state == "succeeded"
            assert (await sql(c, "SELECT state FROM v5_attempts WHERE attempt_id=:a", a=claim.attempt))[0] == "lost"
        elif action == "supersede":
            assert result.run_state == "superseded" and result.display == winner.version_id
        else:
            assert result.display == old.version_id and result.run_state == "failed"


@integration
async def test_rollback_retry_and_lost_confirmation(factory, store, monkeypatch):
    from sqlalchemy.ext.asyncio.session import AsyncSessionTransaction
    async with scenario(factory, store, monkeypatch, 1) as c:
        a, _ = await make(c)
        rid = await queue(c, "rollback", target=2, force=True)
        async def rollback(*args):
            raise ValueError
        with monkeypatch.context() as patch:
            patch.setattr(stage, "audit", rollback)
            assert not await c.worker.run_once()
        failed = await status(c, rid)
        assert failed.display == a.version_id and not failed.version_id and failed.run_state == "failed"
        other, _ = await make(c, "other", force=True)
        retry = await queue(c, "retry", mode="retry", parent_id=str(rid), target=2)
        assert (await status(c, retry)).snapshot["parent_markdown"] == str(a.markdown_id)
        exit_transaction, finish = AsyncSessionTransaction.__aexit__, c.worker._finish
        dropped = []

        async def winner(db, *args):
            await finish(db, *args)
            db.info["version_won"] = True

        async def drop(self, *args):
            await exit_transaction(self, *args)
            if self.session.info.get("version_won"):
                dropped.append(True)
                raise OSError("synthetic acknowledgement loss")

        with monkeypatch.context() as patch:
            patch.setattr(c.worker, "_finish", winner)
            patch.setattr(AsyncSessionTransaction, "__aexit__", drop)
            assert await c.worker.run_once()
        result = await status(c, retry)
        assert dropped == [True] and result.display == result.version_id != other.version_id
        assert (await read(c, result.display))["parent_markdown"] == str(a.markdown_id)


@integration
async def test_input_loss_control_and_version_pin(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch, 1) as c:
        a, _ = await make(c)
        rid = await queue(c, "pending", target=2, force=True)
        await revoke_permission(c, "control")
        assert (await c.http.post(f"{c.path}/{rid}/cancel")).status_code == 403
        # Simulate missing authority bytes for this test's private LocalOriginals only.
        key = (await sql(c, """SELECT object_key FROM v5_artifacts JOIN stored_objects USING(object_id,generation)
            WHERE artifact_id=:a""", a=a.markdown_id))[0]
        path = c.worker.bundles.path(key)
        missing = path.with_suffix(".offline")
        path.rename(missing)
        try:
            c.worker.attempts = 1
            assert not await c.worker.run_once() and len(c.requests) == 1
            assert (await c.http.get(f"{c.url}/{a.version_id}")).status_code == 503
        finally:
            missing.rename(path)
        final = await status(c, rid)
        assert final.run_state == "failed" and final.display == a.version_id and not final.pins
        assert (await read(c, a.version_id))["markdown_id"] == str(a.markdown_id)


@integration
async def test_retry_one_image_and_decline_corrupt_hit(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch) as c:
        async def transient():
            if len(c.requests) == 2:
                raise httpx.ReadTimeout("single retry")

        c.fault = transient
        first, original = await make(c)
        assert len(c.requests) == 3 and c.requests[1] == c.requests[2] != c.requests[0]
        selected = original["images"][0]["image_id"]
        latest, changed = await make(c, "force", force=True, image_ids=[selected])
        cid = UUID(changed["images"][0]["caption_id"])
        path = c.worker.bundles.path((await sql(c, """SELECT object_key FROM v5_artifacts
            JOIN stored_objects USING(object_id,generation) WHERE artifact_id=:id""", id=cid))[0])
        offline = path.with_suffix(".offline")
        path.rename(offline)
        try:
            _, result = await make(c, "fallback", version_id=str(first.version_id), image_ids=[selected])
            assert len(c.requests) == 4 and result["images"] == original["images"]
        finally:
            offline.rename(path)
        assert (await read(c, latest.version_id))["images"] == changed["images"]

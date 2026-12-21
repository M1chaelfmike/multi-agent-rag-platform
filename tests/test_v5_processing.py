"""S5 only. Real S1.2 login, isolated service per test, no model or network transport."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from uuid import UUID, uuid4
from zipfile import ZipFile

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.repositories.knowledge import allow
from app.services import authentication
from app.services.parse_bundle import Binding, Pipeline, manifest
from app.services.processing_worker import Lost, Worker
from tests.test_v5_assets import accepted, call, integration, pdf, row, store, upload
from tests.test_v5_authorization import change, policy
from tests.test_v5_knowledge import kb_manager, actor, attach, blocked as waiting, document, library, member


def package(extra=None):
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("input/auto/input.md", "# S5\n![one](images/test.png)")
        archive.writestr("input/auto/images/test.png", b"\x89PNG\r\n\x1a\nsynthetic")
        archive.writestr("input/auto/input_middle.json", '{"pdf_info":[]}')
        archive.writestr("input/auto/input_content_list.json", "[]")
        if extra:
            archive.writestr(extra, "malformed")
    return buf.getvalue()


class Mock:
    def __init__(self):
        self.calls = 0
        self.raw = package()
        self.task = "task-1"

    async def handle(self, request):
        assert request.url.host == "mineru.invalid"
        if request.method == "POST":
            assert request.url.path == "/tasks" and b"%PDF-" in request.content and len(request.content) < 100000
            self.calls += 1
            return httpx.Response(202, json={"task_id": self.task})
        if request.url.path == "/tasks/task-1":
            return httpx.Response(200, json={"status": "completed"})
        assert request.url.path == "/tasks/task-1/result"
        return httpx.Response(200, content=self.raw)


async def sql(ctx, query, **args):
    async with ctx.factory.begin() as db:
        result = await db.execute(text(query), args)
        if result.returns_rows:
            return result.one()


async def grant(ctx, uid=None, doc=None):
    # The first grant exists only on this isolated synthetic document.
    async with ctx.factory.begin() as db:
        assert await db.scalar(text("SELECT current_database()")) == "cdp_v5_s6_check"
        await allow(db, ctx.binding.service, UUID(uid or ctx.uid), {"process", "control"}, doc_id=UUID(doc or ctx.doc))


@asynccontextmanager
async def example(factory, store, *, seed=True, confidential=True, actor_session=kb_manager):
    async with actor_session(factory, store) as (http, uid, name):
        kb = await library(http)
        asset = accepted(await upload(http, pdf()))
        doc = document(await attach(http, kb, asset, confidential=confidential))
        binding = Binding(uuid4(), "1"*64, "2"*64)
        mock = Mock()
        ctx = SimpleNamespace(http=http, kb=kb, uid=uid, name=name, doc=doc, asset=asset, mock=mock,
                              path=f"{kb}/documents/{doc}/runs", binding=binding, factory=factory, store=store)
        await sql(ctx, """INSERT INTO principals(principal_id,issuer,subject,kind,status)
                      VALUES(:id,'internal',:name,'service','active')""",
                  id=binding.service, name="mineru-" + binding.service.hex)
        http._transport.app.state.processing_binding = binding
        ctx.pipeline = Pipeline(binding, httpx.MockTransport(mock.handle), "https://mineru.invalid")
        ctx.worker = Worker(factory, store, ctx.pipeline, timeout=8)
        if seed:
            await grant(ctx)
        yield ctx


async def queue(c, key="parse", *, http=None, path=None, status=202, target=1, **options):
    response = await (http or c.http).post(path or c.path, headers={"Idempotency-Key": key},
                                            json=dict(target=target, **options))
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    if status == 202:
        assert set(response.json()) == {"run_id"}
        return UUID(response.json()["run_id"])
    return response.json()


async def state(c, rid):
    return await sql(c, """SELECT r.run_state AS state,r.cancellation_state AS cancel,r.publish_eligible,
          s.state AS step,s.winner_id,s.current_attempt_id,s.fencing_token,r.snapshot,r.service_id,
          r.completed_mask,d.target_run_id,d.display_version_id AS display,d.retrieval_version_id AS retrieval,
          d.candidate_version_id AS preview,v.parse_id AS av,e.direction,
          (SELECT count(*) FROM pins p WHERE p.run_id=r.run_id AND released_at IS NULL) AS pins
          FROM v5_runs r JOIN kb_documents d ON d.kb_document_id=r.doc_id JOIN v5_stages s USING(run_id)
          LEFT JOIN v5_versions v ON v.run_id=r.run_id LEFT JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id
          WHERE r.run_id=:r""", r=rid)


async def cancel(c, rid):
    response = await c.http.post(f"{c.path}/{rid}/cancel")
    assert response.status_code == 200, response.text
    return response.json()


@integration
async def test_protocol_publish_reuse_force_and_lineage(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        before = await state(c, rid)
        assert before.pins == 1 and before.service_id == c.binding.service and not before.display
        assert await c.worker.run_once()
        a = await state(c, rid)
        assert a.state == a.step == "succeeded" and a.winner_id and a.completed_mask == 1
        assert a.display and not a.retrieval and not a.preview and not a.pins and a.direction == "output"
        rid2 = await queue(c, "repeat")
        assert await c.worker.run_once()
        b = await state(c, rid2)
        assert a.av == b.av and a.display != b.display and b.direction == "reuse" and c.mock.calls == 1
        rid3 = await queue(c, "force", force=True)
        assert await c.worker.run_once()
        d = await state(c, rid3)
        assert d.av != a.av and c.mock.calls == 2
        assert (await sql(c, """SELECT count(*) FROM pins p JOIN v5_artifacts v USING(object_id,generation)
                WHERE v.artifact_id=:av AND p.released_at IS NULL""", av=a.av))[0] == 3
        assert (await sql(c, """SELECT count(DISTINCT object_key) FROM stored_objects o JOIN v5_artifacts a
                USING(object_id,generation) WHERE a.doc_id=:d AND o.state='live'""", d=UUID(c.doc)))[0] == 2
        assert not await c.worker.run_once()


@integration
async def test_admission_replay_snapshot_and_disclosure(factory, store, monkeypatch):
    async with example(factory, store, seed=False) as c, actor(factory, store) as (b, uid, _):
        # Managers inherit processing rights. An explicit deny must override them.
        await sql(c, """INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
            VALUES(gen_random_uuid(),:actor,:doc,'process','deny')""", actor=UUID(c.uid), doc=UUID(c.doc))
        await queue(c, status=403)
        hidden = await queue(c, http=b, status=404)
        assert hidden == await queue(c, http=b, path=c.path.replace(c.doc, str(uuid4())), status=404)
        await sql(c, """UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
            WHERE doc_id=:doc AND grantee_id=:actor AND action='process' AND effect='deny'""",
            actor=UUID(c.uid), doc=UUID(c.doc))
        await grant(c)
        for stage in (2, 3, 4):
            assert (await queue(c, target=stage, status=409))["detail"] == "STAGE_UNAVAILABLE"
        await queue(c, options={"password": "invalid"}, status=400)
        with monkeypatch.context() as patch:
            async def fault(*args, **kwargs):
                raise OSError
            patch.setattr("app.services.processing.Processing.log", fault)
            await queue(c, status=503)
        assert (await sql(c, """SELECT count(*) FROM v5_runs WHERE doc_id=:d""", d=UUID(c.doc)))[0] == 0
        assert (await row(factory, c.asset)).protections == 2
        a, b_id = await asyncio.gather(queue(c, mode="advance"), queue(c, mode="advance"))
        assert a == b_id and (await row(factory, c.asset)).protections == 3
        await queue(c, status=409, force=True)
        assert (await c.http.patch(c.kb, json={"rev": 0, "settings": {"language": "en"}})).status_code == 200
        assert await queue(c, mode="advance") == a
        assert (await state(c, a)).snapshot["compute"]["options"]["language"] == "ch"
        assert (await b.get(f"{c.path}/{a}")).status_code == 404
        assert await c.worker.run_once()
        assert (await c.http.get(f"{c.path}/{a}")).json()["state"] == "succeeded"
        rid = await queue(c, "changed")
        assert (await state(c, rid)).snapshot["compute"]["options"]["language"] == "en"
        assert await c.worker.run_once() and c.mock.calls == 2


async def expire(c, claim):
    await sql(c, """UPDATE v5_attempts SET heartbeat=clock_timestamp()-interval '2 seconds',
              lease_expires_at=clock_timestamp()-interval '1 second' WHERE attempt_id=:a""", a=claim.attempt)


async def due(c, rid):
    await sql(c, "UPDATE v5_stages SET due=clock_timestamp() WHERE run_id=:r", r=rid)


@integration
async def test_claim_reclaim_stale_and_retry(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        workers = [Worker(factory, store, c.pipeline, attempts=3) for _ in range(2)]
        gate = asyncio.Barrier(2)

        async def compete(w):
            await gate.wait()
            return w, await w.claim()

        winners = [(w, t) for w, t in await asyncio.gather(*(compete(w) for w in workers)) if t]
        assert len(winners) == 1
        w, old = winners[0]
        thief = next(x for x in workers if x != w)
        with pytest.raises(Lost):
            await thief.heartbeat(old)
        initial = (await sql(c, "SELECT lease_expires_at FROM v5_attempts WHERE attempt_id=:a", a=old.attempt))[0]
        prepared = await w.prepare(old, package())
        await w.heartbeat(old, 50)
        assert (await sql(c, "SELECT lease_expires_at FROM v5_attempts WHERE attempt_id=:a", a=old.attempt))[0] > initial
        await expire(c, old)
        new = await thief.claim()
        assert new.token == 2 and new.namespace != old.namespace
        for op in (w.heartbeat(old), w.fail(old, False), w.publish(old, prepared), w.prepare(old, package())):
            with pytest.raises(Lost):
                await op
        assert (await state(c, rid)).pins == 1
        await thief.fail(new, True)
        pending = await state(c, rid)
        assert pending.step == "retry_wait" and pending.pins == 1 and not pending.current_attempt_id
        await due(c, rid)
        last = await thief.claim()
        assert last.token == 3
        await thief.fail(last, True)
        final = await state(c, rid)
        assert final.state == "failed" and not final.pins and not final.display and not final.target_run_id
        assert (await sql(c, "SELECT state FROM v5_attempts WHERE attempt_id=:a", a=old.attempt))[0] == "lost"
        retry = await queue(c, "retry", mode="retry", parent_id=str(rid))
        assert retry != rid and await c.worker.run_once()
        assert (await state(c, retry)).fencing_token == 1


@integration
async def test_locked_heartbeat_and_publish_after_deadline(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        for purpose in ("heartbeat", "publish"):
            old = await c.worker.claim()
            output = await c.worker.prepare(old, package())
            async with factory.begin() as db:
                await db.execute(text("""UPDATE v5_attempts SET heartbeat=clock_timestamp()-interval '2 seconds',
                    lease_expires_at=clock_timestamp()-interval '1 second' WHERE attempt_id=:a"""), {"a": old.attempt})
                late = asyncio.create_task(c.worker.heartbeat(old) if purpose == "heartbeat"
                                           else c.worker.publish(old, output))
                await waiting(db)
            with pytest.raises(Lost):
                await late
        assert await c.worker.run_once()
        assert (await state(c, rid)).fencing_token == 3


@integration
@pytest.mark.parametrize("first", ["cancel", "publish"])
async def test_cancellation_race(factory, store, monkeypatch, first):
    async with example(factory, store) as c:
        queued = await queue(c)
        assert (await cancel(c, queued))["state"] == "cancelled"
        assert not await c.worker.claim() and not (await state(c, queued)).pins
        rid = await queue(c, "race")
        ticket = await c.worker.claim()
        output = await c.worker.prepare(ticket, package())
        barrier = asyncio.Barrier(2)
        from app.services import processing
        owner, attr = (processing, "stop") if first == "cancel" else (c.worker, "_finish")
        original = getattr(owner, attr)

        async def hold(db, *args):
            await original(db, *args)
            await barrier.wait()
            await waiting(db)

        monkeypatch.setattr(owner, attr, hold)
        tasks = dict(cancel=cancel(c, rid), publish=c.worker.publish(ticket, output))
        leader = asyncio.create_task(tasks.pop(first))
        await asyncio.wait_for(barrier.wait(), 4)
        follower = asyncio.create_task(tasks.popitem()[1])
        if first == "cancel":
            assert (await leader)["cancellation"] == "requested"
            with pytest.raises(Lost):
                await follower
            assert (await state(c, rid)).pins == 1
            monkeypatch.setattr(owner, attr, original)
            assert not await c.worker.run_once()
            final = await state(c, rid)
            assert final.state == "cancelled" and not final.pins and not final.av and not final.display
        else:
            assert await leader and (await follower)["state"] == "succeeded"
            final = await state(c, rid)
            assert final.winner_id == ticket.attempt and final.display and not final.pins


@integration
async def test_document_generation_wins_over_live_attempt(factory, store, monkeypatch):
    async with example(factory, store) as c:
        a = await queue(c)
        old = await c.worker.claim()
        prepared = await c.worker.prepare(old, package())
        barrier = asyncio.Barrier(2)
        from app.services import processing
        real = processing.supersede

        async def hold(db, doc, grace):
            await barrier.wait()
            await waiting(db)
            await real(db, doc, grace)

        monkeypatch.setattr(processing, "supersede", hold)
        newer = asyncio.create_task(queue(c, "new", force=True))
        await asyncio.wait_for(barrier.wait(), 4)
        with pytest.raises(Lost):
            await c.worker.publish(old, prepared)
        b = await newer
        assert (await state(c, a)).state == "superseded" and not (await state(c, a)).pins
        assert (await state(c, b)).pins == 1 and await c.worker.run_once()
        with pytest.raises(Lost):
            await c.worker.publish(old, prepared)
        assert (await state(c, b)).display and not (await state(c, a)).av


@integration
async def test_revocation_and_cross_user_reuse(factory, store):
    async with example(factory, store) as c, kb_manager(factory, store) as (b, uid, _):
        b._transport.app.state.processing_binding = c.binding
        await member(c.http, c.kb, uid, actions=["view"])
        path = policy("doc", c.doc)
        rev = await change(c.http, path, uid, 0, "view")
        rev = await change(c.http, path, uid, rev, "process", "deny")
        await queue(c, http=b, status=403)
        rev = await change(c.http, path, uid, rev, "process")
        own = await queue(c)
        assert await c.worker.run_once()
        other = await queue(c, http=b)
        assert (await b.get(f"{c.path}/{own}")).status_code == 404
        assert await c.worker.run_once() and c.mock.calls == 2
        assert (await state(c, own)).av != (await state(c, other)).av
        rid = await queue(c, "working", http=b)
        t = await c.worker.claim()
        staged = await c.worker.prepare(t, package())
        current = (await c.http.get(f"{c.kb}/documents/{c.doc}")).json()["rev"]
        await change(c.http, path, uid, current, "process", "deny")
        await queue(c, "working", http=b, status=403)
        with pytest.raises(Lost):
            await c.worker.publish(t, staged)
        await expire(c, t)
        assert not await c.worker.run_once()
        assert (await state(c, rid)).state == "failed" and not (await state(c, rid)).pins


@integration
@pytest.mark.parametrize("subject", ["service", "user"])
async def test_disable_during_external_call(factory, store, subject):
    async with example(factory, store) as c:
        rid = await queue(c)
        entered = asyncio.Barrier(2)
        released = asyncio.Barrier(2)

        async def delayed(request):
            await entered.wait()
            await released.wait()
            return await c.mock.handle(request)

        c.pipeline.transport = httpx.MockTransport(delayed)
        job = asyncio.create_task(c.worker.run_once())
        await asyncio.wait_for(entered.wait(), 4)
        if subject == "user":
            await call(factory, authentication.manage, "disable", c.name)
        else:
            await sql(c, "UPDATE principals SET status='disabled' WHERE principal_id=:s", s=c.binding.service)
        await released.wait()
        assert not await job and c.mock.calls == 1
        final = await state(c, rid)
        assert not final.display and not final.av
        await sql(c, """UPDATE v5_attempts SET heartbeat=clock_timestamp()-interval '2 seconds',
                    lease_expires_at=clock_timestamp()-interval '1 second' WHERE run_id=:r""", r=rid)
        assert not await c.worker.run_once()
        assert not (await state(c, rid)).pins


@integration
async def test_independent_doc_pin_and_wrong_owner(factory, store):
    async with example(factory, store) as c:
        other_kb = await library(c.http, "other")
        doc = document(await attach(c.http, other_kb, c.asset, key="other"))
        await grant(c, doc=doc)
        # Simulate the post-deletion S2 state while retaining both independent source pins.
        async with factory.begin() as db:
            await db.execute(text("UPDATE assets SET state='revoked' WHERE asset_id=:a"), {"a": UUID(c.asset)})
            await db.execute(text("UPDATE pins SET released_at=clock_timestamp() WHERE asset_id=:a"),
                             {"a": UUID(c.asset)})
        a = await queue(c)
        b = await queue(c, path=f"{other_kb}/documents/{doc}/runs")
        assert (await row(factory, c.asset)).protections == 4
        t = await c.worker.claim()
        with pytest.raises(Lost):
            await c.worker.heartbeat(replace(t, run=b))
        await c.worker.publish(t, await c.worker.prepare(t, package()))
        assert await c.worker.run_once() and c.mock.calls == 1
        assert (await state(c, a)).av != (await state(c, b)).av
        assert (await row(factory, c.asset)).protections == 2
        third = await queue(c, "third")
        fourth = await queue(c, "fourth", path=f"{other_kb}/documents/{doc}/runs")
        await cancel(c, third)
        assert (await state(c, fourth)).pins == 1 and (await row(factory, c.asset)).protections == 3
        assert await c.worker.run_once()


@integration
async def test_integrity_storage_and_malicious_results(factory, store, monkeypatch):
    async with example(factory, store) as c:
        source = store.root / "originals" / (await row(factory, c.asset)).object_key
        saved = source.read_bytes()
        source.write_bytes(b"X" + saved[1:])
        await queue(c, status=503)
        source.write_bytes(saved)
        rid = await queue(c)
        source.write_bytes(b"X" + saved[1:])
        assert not await c.worker.run_once() and not c.mock.calls
        assert (await state(c, rid)).state == "failed"
        source.write_bytes(saved)
        assert await queue(c, "ok") and await c.worker.run_once()
        display = (await state(c, rid)).display
        for key in ("task", "zip", "storage"):
            rid = await queue(c, key, force=True)
            with monkeypatch.context() as patch:
                if key == "task":
                    patch.setattr(c.mock, "task", "../../invalid")
                if key == "zip":
                    patch.setattr(c.mock, "raw", package("../input.md"))
                if key == "storage":
                    def broken(*args):
                        raise OSError
                    patch.setattr(c.worker.bundles, "seal", broken)
                assert not await c.worker.run_once()
            final = await state(c, rid)
            assert final.display == display and not final.av
            if key == "storage":
                assert final.pins and final.step == "retry_wait"
                assert (await sql(c, """SELECT o.state FROM stored_objects o JOIN v5_attempts a USING(attempt_id)
                                         WHERE a.run_id=:r""", r=rid))[0] == "staged"
                await due(c, rid)
                assert await c.worker.run_once()
            else:
                assert not final.pins and final.state == "failed"


def test_archive_policy():
    for name in ("../a.md", "/a.md", "C:/evil.json", "a\\evil.json", "input/auto/INPUT.md",
                 "input/auto/nul.png", "x:ads.png", "more.md", "payload.exe"):
        with pytest.raises(ValueError):
            manifest(package(name))


@integration
async def test_rollback_commit_unknown_and_immutable_winner(factory, store, monkeypatch):
    async with example(factory, store) as c:
        rid = await queue(c)
        t = await c.worker.claim()
        output = await c.worker.prepare(t, package())
        with monkeypatch.context() as patch:
            async def abort(*args):
                raise OSError
            patch.setattr(c.worker, "_finish", abort)
            with pytest.raises(OSError):
                await c.worker.publish(t, output)
        pending = await state(c, rid)
        assert pending.pins and not pending.av and not pending.display
        key = (await sql(c, "SELECT object_key FROM stored_objects WHERE object_id=:o AND state='staged'",
                         o=output.object_id))[0]
        with pytest.raises(FileExistsError):
            c.worker.bundles.seal(key, b"wrong")
        from sqlalchemy.ext.asyncio.session import AsyncSessionTransaction
        original = AsyncSessionTransaction.__aexit__

        lost_ack = []
        finish = c.worker._finish

        async def mark_publication(db, *args):
            await finish(db, *args)
            db.info["published"] = True

        async def disconnect(self, *args):
            await original(self, *args)
            if self.session.info.get("published"):
                lost_ack.append(True)
                raise OSError("lost acknowledgement")

        with monkeypatch.context() as patch:
            patch.setattr(c.worker, "_finish", mark_publication)
            patch.setattr(AsyncSessionTransaction, "__aexit__", disconnect)
            assert await c.worker.publish(t, output)
        assert lost_ack == [True]
        assert await c.worker.publish(t, output)
        with pytest.raises(Lost):
            await c.worker.publish(t, replace(output, artifact_id=uuid4()))
        final = await state(c, rid)
        assert final.winner_id == t.attempt and not final.pins and final.av == output.artifact_id


@integration
async def test_schema_guards_and_legacy_isolation(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        for statement, code in [
            ("UPDATE v5_runs SET snapshot='{}' WHERE run_id=:r", "42501"),
            ("UPDATE v5_runs SET service_id=actor_id WHERE run_id=:r", "42501"),
            ("UPDATE v5_stages SET state='running' WHERE run_id=:r", "23514"),
            ("""INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,due,priority,state)
                VALUES(gen_random_uuid(),gen_random_uuid(),gen_random_uuid(),'parse','root',now(),0,'queued')""", "23503"),
            ("""INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
                SELECT doc_id,stage_id,'output','root',gen_random_uuid() FROM v5_stages WHERE run_id=:r""", "23503")]:
            with pytest.raises(DBAPIError) as error:
                await sql(c, statement, r=rid)
            assert error.value.orig.sqlstate == code
        assert (await sql(c, "SELECT count(*) FROM processing_runs"))[0] == 0
        assert not await Worker(factory, store, Pipeline(replace(c.binding, service=uuid4()),
                               c.pipeline.transport, "https://mineru.invalid")).claim()
        assert await c.worker.run_once()


@integration
async def test_invalid_reuse_proof_and_retirement(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        assert await c.worker.run_once()
        final = await state(c, rid)
        key = (await sql(c, """SELECT object_key FROM stored_objects JOIN v5_artifacts USING(object_id,generation)
                       WHERE artifact_id=:av""", av=final.av))[0]
        path = c.worker.bundles.path(key)
        path.chmod(0o600)
        path.write_bytes(b"corrupt")
        path.chmod(0o400)
        new = await queue(c, "miss")
        assert await c.worker.run_once() and c.mock.calls == 2
        assert (await state(c, new)).av != final.av
        last = await queue(c, "retire")
        t = await c.worker.claim()
        route = f"{c.kb}/documents/{c.doc}"
        rev = (await c.http.get(route)).json()["rev"]
        removed = await c.http.request("DELETE", route, json={"rev": rev})
        assert removed.status_code == 200
        with pytest.raises(Lost):
            await c.worker.heartbeat(t)
        after = await state(c, last)
        assert after.state == "superseded" and not after.pins and not after.display and not after.target_run_id


@integration
async def test_process_expiry_after_wait(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        ticket = await c.worker.claim()
        output = await c.worker.prepare(ticket, package())
        async with factory.begin() as db:
            await db.execute(text("SELECT 1 FROM kb_documents WHERE kb_document_id=:d FOR UPDATE"),
                             {"d": UUID(c.doc)})
            # The manager's current private KB membership authorizes processing.
            # Expire it while publication waits for the document row lock.
            deadline = await db.scalar(text("""WITH retired AS (
                UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
                WHERE kb_id=:kb AND grantee_id=:actor AND action='view' AND revoked_at IS NULL
                RETURNING grantee_id,kb_id)
                INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect,expiry)
                SELECT gen_random_uuid(),grantee_id,kb_id,'view','allow',clock_timestamp()+interval '300 ms'
                FROM retired RETURNING expiry"""), {"kb": UUID(c.kb.split("/")[-1]), "actor": UUID(c.uid)})
            assert deadline is not None
            late = asyncio.create_task(c.worker.publish(ticket, output))
            await waiting(db)
            async with asyncio.timeout(1):
                while await db.scalar(text("SELECT clock_timestamp()")) <= deadline:
                    await asyncio.sleep(0.01)
        with pytest.raises(Lost):
            await late
        await expire(c, ticket)
        assert not await c.worker.run_once()
        final = await state(c, rid)
        assert not final.display and not final.pins and not final.av and final.state == "failed"


@integration
async def test_expired_heartbeat_vs_takeover_and_autonomous_renewal(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        old = await c.worker.claim()
        await expire(c, old)
        peer = Worker(factory, store, c.pipeline, lease=2, timeout=8)
        gate = asyncio.Barrier(2)

        async def revive():
            await gate.wait()
            with pytest.raises(Lost):
                await c.worker.heartbeat(old)

        async def take():
            await gate.wait()
            return await peer.claim()

        _, ticket = await asyncio.gather(revive(), take())
        # SKIP LOCKED may yield the row to the stale writer for one poll.
        if not ticket:
            ticket = await peer.claim()
        assert ticket and ticket.token == 2 and (await state(c, rid)).current_attempt_id == ticket.attempt
        await peer.fail(ticket, True)
        await due(c, rid)
        observed = []

        async def hold(request):
            if request.method == "POST":
                async def beat():
                    return (await sql(c, """SELECT heartbeat FROM v5_attempts WHERE run_id=:r
                                        AND state='running'""", r=rid))[0]
                first = await beat()
                async with asyncio.timeout(1.8):
                    while await beat() == first:
                        await asyncio.sleep(0.05)
                observed.append(True)
            return await c.mock.handle(request)

        c.pipeline.transport = httpx.MockTransport(hold)
        assert await peer.run_once() and observed == [True]
        final = await state(c, rid)
        assert final.fencing_token == 3 and not final.pins and final.display


@integration
async def test_null_root_and_orphan_artifact_rejected(factory, store):
    async with example(factory, store) as c:
        rid = await queue(c)
        t = await c.worker.claim()
        prepared = await c.worker.prepare(t, package())
        for statement, code in [
            ("""INSERT INTO v5_runs(run_id,doc_id,actor_id,content_id,request_key,request_digest,target,mode,
                    snapshot,publish_generation,run_state,service_id,service_epoch,actor_epoch,delegated_action)
                SELECT gen_random_uuid(),NULL,actor_id,content_id,'invalid',request_digest,1,mode,snapshot,
                    publish_generation,'queued',service_id,service_epoch,actor_epoch,delegated_action
                FROM v5_runs WHERE run_id=:rid""", "23502"),
            ("""INSERT INTO v5_artifacts(artifact_id,doc_id,producer_id,kind,slot,reuse_scope_type,reuse_scope_key,
                input_fp,config_fp,model_fp,implementation_rev,schema_rev,snapshot,sha,size,object_id,generation,
                state,verified_at) SELECT gen_random_uuid(),:doc,gen_random_uuid(),'parse','root','document',:doc,
                checksum,checksum,checksum,'test','test','{}',checksum,size,object_id,generation,'verified',
                clock_timestamp() FROM stored_objects WHERE object_id=:oid""", "23503")]:
            with pytest.raises(DBAPIError) as rejected:
                await sql(c, statement, rid=rid, doc=UUID(c.doc), oid=prepared.object_id)
            assert rejected.value.orig.sqlstate == code
        assert not (await state(c, rid)).av
        assert await c.worker.publish(t, prepared)

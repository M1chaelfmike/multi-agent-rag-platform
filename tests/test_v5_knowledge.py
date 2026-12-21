"""S3 only. Synthetic users, private temporary files, real PostgreSQL and in-process HTTPS."""
import asyncio
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.api import knowledge
from app.repositories import assets as sources
from app.services.knowledge import Knowledge
from app.services.private_assets import Assets
from tests.test_v5_assets import accepted, auth, call, due, integration, pdf, row, store, upload, user
from tests.test_v5_identity import ADMIN, LOGOUT, management_store

ROOT = "/api/v1/knowledge"


@pytest.mark.asyncio
@pytest.mark.parametrize("state,constraint", [
    ("23505", "uq_v5_kb_active"), ("23505", "v5_knowledge_bases_pkey"),
    ("23514", "uq_v5_kb_active"), ("23505", None),
])
async def test_library_flush_only_translates_active_slug_conflict(state, constraint):
    driver = Exception("database constraint")
    driver.constraint_name = constraint
    wrapper = Exception("driver wrapper")
    wrapper.sqlstate = state
    wrapper.__cause__ = driver
    failure = IntegrityError("INSERT", {}, wrapper)
    service = SimpleNamespace(db=SimpleNamespace(flush=AsyncMock(side_effect=failure)))
    if state == "23505" and constraint == "uq_v5_kb_active":
        with pytest.raises(sources.Conflict):
            await Knowledge._flush_library(service)
    else:
        with pytest.raises(IntegrityError) as caught:
            await Knowledge._flush_library(service)
        assert caught.value is failure


@integration
async def test_duplicate_active_kb_name_is_conflict_on_create_and_rename(factory, store):
    async with kb_manager(factory, store) as (http, _, _):
        first = await library(http, "original")
        second = await library(http, "second")
        duplicate = await http.post(ROOT, json={"slug": "original", "confidentiality": False})
        assert duplicate.status_code == 409
        assert (await http.patch(second, json={"rev": 0, "slug": "original"})).status_code == 409
        assert (await http.get(first)).json()["slug"] == "original"
        assert (await http.get(second)).json()["slug"] == "second"


@asynccontextmanager
async def actor(factory, store):
    async with user(factory, store) as (http, uid, name):
        http._transport.app.include_router(knowledge.router, prefix="/api/v1")
        yield http, str(uid), name


@asynccontextmanager
async def kb_manager(factory, store):
    """Create the KB owner through V5 user management, leaving peers as USER."""
    from app.api import private_assets
    from tests.test_phase2_knowledge_permissions import kb_signed_in, set_confidential
    from tests.test_v5_user_admin import create_account, ensure_super_admin

    async with factory() as db:
        admin = await db.scalar(text("SELECT user_id FROM user_accounts WHERE role='SUPER_ADMIN'"))
    if admin is None:
        admin, _, _ = await ensure_super_admin(factory)
    owner, password = await create_account(factory, admin, "manager", role="ADMIN")
    # Legacy documents default to confidential. Only the designated owner receives this right.
    await set_confidential(factory, owner.user_id)
    async with kb_signed_in(factory, store, owner.employee_id, password) as http:
        http._transport.app.include_router(private_assets.router, prefix="/api/v1")
        yield http, str(owner.user_id), owner.employee_id


async def library(http, slug="one"):
    # These legacy regressions exercise unchanged non-confidential behavior.
    response = await http.post(ROOT, json={"slug": slug, "confidentiality": False})
    assert response.status_code == 201
    return ROOT + "/" + response.json()["kb_id"]


async def member(http, kb, uid, rev=0, actions=("view", "add")):
    response = await http.put(f"{kb}/members/{uid}", json=dict(rev=rev, actions=actions))
    assert response.status_code == 200 and response.json()["rev"] == rev + 1


async def deny_reuse(factory, uid, doc):
    async with factory.begin() as db:
        await db.execute(text("""UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
            WHERE doc_id=:d AND grantee_id=:u AND action='reuse' AND revoked_at IS NULL"""),
            {"u": UUID(uid), "d": UUID(doc)})
        await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
            VALUES(gen_random_uuid(),:u,:d,'reuse','deny')"""), {"u": UUID(uid), "d": UUID(doc)})


async def attach(http, kb, asset, key="attach", **options):
    return await http.post(kb + "/documents", headers={"Idempotency-Key": key},
                           json={"asset_id": asset, "name": "document", **options})


def document(response):
    assert response.status_code == 202, response.text
    assert response.headers["cache-control"] == "no-store"
    assert set(response.json()) == {"batch_id", "kb_document_id"}
    return response.json()["kb_document_id"]


async def totals(factory, kb):
    async with factory() as db:
        return tuple((await db.execute(text("""
            SELECT (SELECT count(*) FROM kb_documents WHERE kb_id=:k AND state='active'),
                   (SELECT count(*) FROM occurrences o JOIN kb_documents d ON o.doc_id=d.kb_document_id
                    JOIN asset_upload_batches b USING(batch_id)
                    WHERE d.kb_id=:k AND b.operation='attach' AND b.scope_key=d.kb_id::text),
                   (SELECT count(*) FROM pins p JOIN kb_documents d ON p.doc_id=d.kb_document_id
                    JOIN contents c USING(content_id) WHERE d.kb_id=:k AND p.released_at IS NULL
                    AND p.purpose='source' AND (p.object_id,p.generation)=(c.object_id,c.generation)),
                   (SELECT count(*) FROM asset_upload_batches WHERE operation='attach' AND scope_key=cast(:k AS uuid)::text)
        """), {"k": UUID(kb.split("/")[-1])})).one())


@integration
async def test_library_and_identity(factory, store, monkeypatch, management_store):
    async with kb_manager(factory, store) as (a, uid, _), actor(factory, store) as (b, other, name):
        kb = await library(a)
        assert (await a.post(ROOT, json={"slug": "one"})).status_code == 409
        assert (await a.post(ROOT, json={"slug": "fake", "owner_id": other})).status_code == 400
        assert (await a.patch(kb, json={"rev": 0, "state": "gone"})).status_code == 400
        assert (await a.patch(kb, json={"rev": 0, "state": "active"})).status_code == 409
        changed = await a.patch(kb, json={"rev": 0, "slug": "two", "settings": {"language": "en"}})
        assert changed.json()["config_rev"] == 1
        assert (await a.patch(kb, json={"rev": 0, "state": "archived"})).status_code == 409
        assert (await b.get(kb, headers={"X-Principal-Id": uid})).status_code == 404
        assert (await b.get(ROOT)).json() == []
        await member(a, kb, other, 1, ["view"])
        members = (await a.get(kb + "/members")).json()
        assert sorted(m["role"] for m in members) == ["ADMIN", "SUPER_ADMIN", "USER"]
        assert (await b.get(kb)).json()["slug"] == "two"
        assert (await b.get(kb + "/members")).json() == members
        assert (await b.get(kb + "/member-options")).status_code == 403
        # S4 distinguishes a visible KB lacking manage/add from a hidden KB.
        assert (await b.patch(kb, json={"rev": 2, "state": "archived"})).status_code == 403
        asset = accepted(await upload(b, pdf()))
        assert (await attach(b, kb, asset)).status_code == 403
        assert (await a.put(f"{kb}/members/{other}", json={"rev": 2, "actions": ["view"]})).status_code == 409
        doc = document(await attach(a, kb, accepted(await upload(a, pdf())), confidential=False))
        path = kb + "/documents/" + doc
        assert (await a.get(path)).status_code == 200
        assert (await a.patch(kb, json={"rev": 2, "state": "archived"})).status_code == 200
        assert (await b.get(path)).status_code == 404
        assert (await attach(b, kb, asset)).status_code == 404
        assert (await a.patch(kb, json={"rev": 3, "state": "active"})).status_code == 200
        await member(a, kb, other, 4, [])
        assert (await attach(b, kb, asset)).status_code == 404
        await member(a, kb, other, 5)
        await call(factory, auth.manage, "disable", name)
        assert (await attach(b, kb, asset)).status_code == 401
        assert (await a.post(LOGOUT)).status_code == 204
        assert (await a.get(kb, headers={"X-Principal-Id": uid})).status_code == 401
        monkeypatch.setenv("CDP_MODEL_ADMIN_ID", "test-operator")
        operator = secrets.token_urlsafe(36)
        monkeypatch.setenv("CDP_MODEL_ADMIN_TOKEN", operator)
        # Use the existing management console's same-origin handshake, then
        # restore the business Origin for the protected S3 request.
        origin = a.headers.pop("Origin")
        assert (await a.post(ADMIN, json={"token": operator}, headers={"Sec-Fetch-Site": "same-origin"})).is_success
        assert (await a.get(ADMIN)).json()["authenticated"]
        a.headers["Origin"] = origin
        assert (await a.get(kb)).status_code == (await a.get(path)).status_code == 401
        assert (await attach(a, kb, asset)).status_code == 401


@integration
async def test_attach_scope_replay_and_retirement(factory, store):
    async with kb_manager(factory, store) as (a, _, _), actor(factory, store) as (b, _, _):
        kb, second = await library(a), await library(a, "two")
        asset = accepted(await upload(a, pdf()))
        foreign = accepted(await upload(b, pdf()))
        assert (await attach(a, kb, foreign)).status_code == 404
        info = await row(factory, asset)
        assert (await attach(a, kb, str(info.content_id))).status_code == 404
        for key in ("creator_id", "owner_id", "content_id", "sha256", "object_key"):
            assert (await attach(a, kb, asset, **{key: str(uuid4())})).status_code == 400
        first = await attach(a, kb, asset, name="alpha")
        doc = document(first)
        assert (await attach(a, kb, asset, name="alpha")).json() == first.json()
        assert (await attach(a, kb, asset, name="beta")).status_code == 409
        assert document(await attach(a, kb, asset, "new", name="beta")) == doc
        other = document(await attach(a, second, asset, name="gamma", overrides={"language": "zh"}))
        assert doc != other and await totals(factory, kb) == (1, 2, 1, 2)
        path = kb + "/documents/" + doc
        assert (await a.get(path)).json()["name"] == "alpha"
        assert (await a.get(second + "/documents/" + doc)).status_code == 404
        assert (await a.patch(path, json={"rev": 0, "name": "renamed"})).json()["rev"] == 1
        assert (await b.patch(path, json={"rev": 1, "name": "guess"})).status_code == 404
        assert (await a.request("DELETE", path, json={"rev": 1})).json()["state"] == "retired"
        assert (await attach(a, kb, asset, name="alpha")).status_code == 404
        assert await totals(factory, kb) == (0, 2, 0, 2)
        assert (await row(factory, asset)).protections == 2
        remaining = (await a.get(second + "/documents/" + other)).json()
        assert remaining["name"] == "gamma" and remaining["overrides"] == {"language": "zh"}
        assert remaining["confidential"] is True and "content_id" not in remaining

@integration
async def test_hidden_vs_empty_and_eligible_order(factory, store):
    async with kb_manager(factory, store) as (a, uid, _), kb_manager(factory, store) as (b, other, _):
        data = pdf()
        one, two = accepted(await upload(a, data)), accepted(await upload(b, data))
        assert one != two and (await row(factory, one)).content_id == (await row(factory, two)).content_id
        hidden, empty = await library(a), await library(a, "empty")
        for kb in (hidden, empty):
            await member(a, kb, other)
        secret = document(await attach(a, hidden, one, name="secret title"))
        await deny_reuse(factory, other, secret)
        listed = await b.get(hidden + "/documents")
        assert [item["kb_document_id"] for item in listed.json()] == [secret]
        assert (await b.get(hidden + "/documents/" + secret)).status_code == 200
        missing = await b.get(hidden + "/documents/" + str(uuid4()))
        assert missing.status_code == 404
        for target in (secret, str(uuid4())):
            response = await attach(b, hidden, two, selected_id=target)
            assert response.status_code == 404 and response.content == missing.content
        results, windows = {}, {}
        for key in ("attach", "next", "attach"):
            for kb in (hidden, empty):
                start = monotonic()
                response = await attach(b, kb, two, key)
                windows.setdefault(kb, []).append(monotonic() - start)
                actual = document(response)
                assert actual == results.setdefault(kb, actual) and secret not in response.text
                assert "secret title" not in response.text
        assert all(min(series) >= 0.19 for series in windows.values())
        assert len(set(results.values())) == 2
        first = results[hidden]
        await deny_reuse(factory, other, first)
        # S4 distinguishes create replay (needs add + view) from reuse replay (needs reuse).
        assert (await attach(b, hidden, two, "next")).status_code == 404
        assert document(await attach(b, hidden, two)) == first
        second = document(await attach(b, hidden, two, "view-only"))
        assert second != first
        async with factory.begin() as db:
            await db.execute(text("""UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
                WHERE doc_id=:d AND grantee_id=:u AND action='reuse' AND effect='deny' AND revoked_at IS NULL"""),
                {"u": UUID(other), "d": UUID(first)})
            await db.execute(text("INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect) "
                                  "VALUES(gen_random_uuid(),:u,:d,'reuse','allow')"), {"u": other, "d": first})
        assert document(await attach(b, hidden, two, "sorted")) == min(first, second)
        explicit = max(first, second)
        assert document(await attach(b, hidden, two, "selected", selected_id=explicit)) == explicit
        assert await totals(factory, hidden) == (3, 6, 3, 6)
        assert {d["kb_document_id"] for d in (await a.get(hidden + "/documents")).json()} == {
            secret, results[hidden], second,
        }


@integration
async def test_atomic_conversion_and_lost_commit(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _):
        kb = await library(a)
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        asset = accepted(await upload(a, pdf(), expires_at=future))
        assert (await attach(a, kb, asset)).status_code == 404
        mode = "abort"
        original = Assets.transaction

        @asynccontextmanager
        async def fault(self):
            writing = False
            async with original(self):
                yield
                writing = self.db.info.pop("admission", False)
                if writing and mode == "abort":
                    event.listen(self.db.sync_session, "before_commit",
                                 lambda s: s.execute(text("SELECT 1/0")), once=True)
            if writing and mode == "lost":
                raise TimeoutError

        claim = sources.claim_receipt

        async def flagged(db, *args):
            db.info["admission"] = True
            return await claim(db, *args)

        monkeypatch.setattr(sources, "claim_receipt", flagged)
        monkeypatch.setattr(Assets, "transaction", fault)
        assert (await attach(a, kb, asset, promote=True)).status_code == 503
        after = await row(factory, asset)
        assert after.ephemeral and after.protections == 1 and await totals(factory, kb) == (0, 0, 0, 0)
        mode = "lost"
        assert (await attach(a, kb, asset, promote=True)).status_code == 503
        assert await totals(factory, kb) == (1, 1, 1, 1)
        mode = "recover"
        result = await attach(a, kb, asset, promote=True)
        doc = document(result)
        assert (await attach(a, kb, asset, promote=True)).json() == result.json()
        final = await row(factory, asset)
        assert not final.ephemeral and final.policy_epoch == after.policy_epoch + 1
        assert final.protections == 2 and final.generation == after.generation
        assert await totals(factory, kb) == (1, 1, 1, 1)
        # Controlled asset revocation. No S9 deletion worker.
        async with factory.begin() as db:
            await db.execute(text("UPDATE assets SET state='revoked',rev=rev+1 WHERE asset_id=:id"), {"id": asset})
            await db.execute(text("UPDATE pins SET released_at=clock_timestamp() WHERE asset_id=:id"), {"id": asset})
            original_file = await sources.lock_original(db, final.content_id)
            await original_file.mark_if_last(db, await sources.now(db), 60)
        assert (await attach(a, kb, asset, promote=True)).status_code == 404
        assert (await a.get(kb + "/documents/" + doc)).status_code == 200
        assert (await row(factory, asset)).protections == 1
        assert (await row(factory, asset)).candidates == 0


async def blocked(db):
    # Observe a real waiter from the lock holder. Timeouts are failures.
    async with asyncio.timeout(3):
        while not await db.scalar(text("""
            SELECT EXISTS (SELECT FROM pg_locks WHERE NOT granted
                           AND pg_backend_pid()=ANY(pg_blocking_pids(pid)))
        """)):
            await asyncio.sleep(0.01)


@integration
async def test_simultaneous_hidden_and_same_actor(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, uid, _), kb_manager(factory, store) as (b, other, _):
        data = pdf()
        one, two = accepted(await upload(a, data)), accepted(await upload(b, data))
        for index, (peer, asset, key, counts) in enumerate((
            (b, two, "attach", (2, 2, 2, 2)),
            (a, one, "different", (1, 2, 1, 2)),
            (a, one, "attach", (1, 1, 1, 1)),
        )):
            kb = await library(a, str(index))
            await member(a, kb, other)
            if index == 0:
                async with factory.begin() as db:
                    for who in (uid, other):
                        await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
                            VALUES(gen_random_uuid(),:u,:kb,'reuse','deny')"""),
                            {"u": UUID(who), "kb": UUID(kb.split("/")[-1])})
            if index == 1:
                secret = document(await attach(b, kb, two))
                await deny_reuse(factory, uid, secret)
                counts = (2, 3, 2, 3)
            original = Knowledge.library
            transaction = Assets.transaction
            barrier = asyncio.Barrier(2)

            @asynccontextmanager
            async def aligned(self):
                async with transaction(self):
                    yield
                if not getattr(self, "prepared", False):
                    self.prepared = True
                    async with asyncio.timeout(4):
                        await barrier.wait()

            winner = None

            async def compete(self, *args):
                nonlocal winner
                result = await original(self, *args)
                if getattr(self.assets, "prepared", False) and winner is None:
                    winner = self
                    await blocked(self.db)
                return result

            with monkeypatch.context() as patch:
                patch.setattr(Knowledge, "library", compete)
                patch.setattr(Assets, "transaction", aligned)
                left, right = await asyncio.gather(attach(a, kb, one), attach(peer, kb, asset, key))
            assert (document(left) == document(right)) == (a is peer)
            assert (left.json()["batch_id"] == right.json()["batch_id"]) == (counts[1] == 1)
            assert await totals(factory, kb) == counts
            if peer is b:
                async with factory.begin() as db:
                    await db.execute(text("""UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
                        WHERE kb_id=:kb AND action='reuse' AND effect='deny' AND revoked_at IS NULL"""),
                        {"kb": UUID(kb.split("/")[-1])})
                await deny_reuse(factory, other, document(left))
                with monkeypatch.context() as patch:
                    winner = None
                    patch.setattr(Knowledge, "library", compete)
                    patch.setattr(Assets, "transaction", aligned)
                    x, y = await asyncio.gather(attach(b, kb, two, "x"), attach(b, kb, two, "y"))
                assert document(x) == document(y) == document(right)
                assert await totals(factory, kb) == (2, 4, 2, 4)


@integration
async def test_locked_rechecks(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _):
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        for case in ("expiry", "archive", "content", "pin", "promotion"):
            kb = await library(a, case)
            asset = accepted(await upload(a, pdf(), key=case, expires_at=future))
            params = {"a": asset, "k": kb.split("/")[-1]}
            original = Assets.transaction
            ready, resume = asyncio.Event(), asyncio.Event()

            @asynccontextmanager
            async def pause(self):
                async with original(self):
                    yield
                if not ready.is_set():
                    ready.set()
                    await resume.wait()

            with monkeypatch.context() as patch:
                patch.setattr(Assets, "transaction", pause)
                task = asyncio.create_task(attach(a, kb, asset, promote=True))
                await asyncio.wait_for(ready.wait(), 5)
                if case == "promotion":
                    promote = Assets.promote_locked
                    expiry = None

                    async def racing(self, target):
                        nonlocal expiry
                        promoted = await promote(self, target)
                        expiry = asyncio.create_task(due(factory, asset))
                        await blocked(self.db)
                        return promoted

                    patch.setattr(Assets, "promote_locked", racing)
                    resume.set()
                    doc = document(await task)
                    assert doc and await totals(factory, kb) == (1, 1, 1, 1)
                    await expiry
                    assert not (await row(factory, asset)).ephemeral
                    continue
                async with factory.begin() as holder:
                    await holder.execute(text({
                        "expiry": "UPDATE assets SET expires_at=clock_timestamp() WHERE asset_id=:a",
                        "archive": "UPDATE v5_knowledge_bases SET state='archived',rev=rev+1 WHERE kb_id=:k",
                        "content": "UPDATE contents SET state='deleting' WHERE content_id="
                                   "(SELECT content_id FROM assets WHERE asset_id=:a)",
                        "pin": "UPDATE pins SET released_at=clock_timestamp() WHERE asset_id=:a",
                    }[case]), params)
                    resume.set()
                    await blocked(holder)
                response = await task
            assert response.status_code == (404 if case in ("archive", "expiry") else 503)
            assert await totals(factory, kb) == (0, 0, 0, 0)
            final = await row(factory, asset)
            assert final.ephemeral
            if case == "expiry":
                assert final.state == "expired" and final.protections == 0 and final.candidates == 1
            if case == "archive":
                assert (await a.get(kb)).json()["state"] == "archived"
            if case == "content":
                assert final.physical == "deleting"
            if case == "pin":
                assert final.protections == 0


@integration
async def test_constraints_generation_and_integrity(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _):
        kb = await library(a)
        asset = accepted(await upload(a, pdf()))
        doc = document(await attach(a, kb, asset))
        async with factory() as db:
            assert not await db.scalar(text("""
                SELECT count(*) FROM pg_index WHERE indrelid='kb_documents'::regclass
                AND indisunique AND pg_get_indexdef(indexrelid) NOT LIKE '%kb_document_id%'
            """))
            assert await db.scalar(text("""
                SELECT count(*) FROM pg_constraint WHERE contype='f'
                AND (conrelid IN ('kb_documents'::regclass,'v5_knowledge_bases'::regclass,'resource_grants'::regclass)
                  OR confrelid IN ('kb_documents'::regclass,'v5_knowledge_bases'::regclass,'resource_grants'::regclass))
                AND confdeltype='r' AND confupdtype='r' AND convalidated
            """)) == 15
            await db.rollback()
            for statement, code in (
                ("UPDATE kb_documents SET creator_id=gen_random_uuid()", "42501"),
                ("UPDATE kb_documents SET state='lost' WHERE kb_document_id=:d", "23514"),
                ("DELETE FROM kb_documents", "42501"),
                ("UPDATE v5_knowledge_bases SET owner_id=gen_random_uuid()", "42501"),
                ("UPDATE v5_knowledge_bases SET state='lost' WHERE kb_id=:k", "23514"),
                ("UPDATE resource_grants SET effect='allow'", "42501"),
                ("INSERT INTO kb_documents(kb_document_id,kb_id,creator_id,content_id,name,state,metadata) "
                 "SELECT gen_random_uuid(),gen_random_uuid(),creator_id,content_id,name,state,metadata "
                 "FROM kb_documents WHERE kb_document_id=:d", "23503"),
            ):
                with pytest.raises(DBAPIError) as error:
                    async with db.begin():
                        await db.execute(text(statement), {"d": doc, "k": kb.split("/")[-1]})
                assert error.value.orig.sqlstate == code
        info = await row(factory, asset)
        with monkeypatch.context() as patch:
            # A stale, already verified generation must fail the final manifest comparison.
            original = Assets.locked

            async def mismatch(self, key):
                pair = await original(self, key)
                if getattr(self, "verified", False):
                    pair[1].obj.generation += 1
                self.verified = True
                return pair

            patch.setattr(Assets, "locked", mismatch)
            assert (await attach(a, kb, asset, "stale")).status_code == 503
        assert (await row(factory, asset)).generation == info.generation
        (store.directory("originals") / info.object_key).write_bytes(b"broken")
        assert (await attach(a, kb, asset, "broken")).status_code == 503
        assert await totals(factory, kb) == (1, 1, 1, 1)

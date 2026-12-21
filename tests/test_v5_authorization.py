"""Opt-in real PostgreSQL, ASGI HTTPS, real login and isolated local originals only."""
import asyncio
import json
import os
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import secrets
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from app.api import authentication, library_documents
from app.db import bootstrap_runtime as runtime, bootstrap_v5 as v5
from app.db.bootstrap_store import BootstrapStore, Candidate
from app.repositories import knowledge as repository
from app.services.authentication import PrincipalContext
from app.services.grants import Grants
from app.services.private_assets import Assets, Unauthorized
from scripts.validate_v5_upgrade import candidates
from tests.test_v5_assets import ROOT as PRIVATE, accepted, auth, call, integration, pdf, row, store, upload
from tests.test_v5_identity import ADMIN, LOGOUT, management_store
from tests.test_v5_knowledge import kb_manager, ROOT, actor, attach, blocked, document, library, member, totals

GRANTS = ROOT + "/grants/"


def policy(kind, key):
    return GRANTS + kind + "_id/" + key.split("/")[-1]


async def change(http, path, who, rev, action, effect="allow", status=200, **more):
    response = await http.put(path + "/" + who, json=dict(rev=rev, action=action, effect=effect, **more))
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    if status == 200:
        return response.json()["rev"]


def audit_engine():
    if path := os.getenv("CDP_S710_AUDIT"):
        assert os.environ["CDP_S12_TEST_DATABASE"] == v5.VALIDATION_DB
        return runtime._temporary(Candidate(
            host="127.0.0.1", port=5432, database=v5.VALIDATION_DB, username=v5.V5_MIGRATOR,
            password=json.loads(Path(path).read_text(encoding="utf8"))["migrator"], ssl_mode="disable",
        ))
    _, op = candidates(BootstrapStore(Path(".v5-dev-data")))
    return runtime._temporary(op)


async def ledger(key):
    # The application has INSERT only. Inspect committed evidence with a separate read-only verifier.
    engine = audit_engine()
    try:
        async with engine.connect() as db:
            await db.execute(text("SET TRANSACTION READ ONLY"))
            await db.execute(text("SET LOCAL lock_timeout='4s'"))
            await db.execute(text("SET LOCAL statement_timeout='5s'"))
            await v5.identity(db, v5.V5_MIGRATOR, validation=True)
            return (await db.execute(text("""
                SELECT actor_id::text,e.action,outcome,g.action,g.effect,g.revoked_at IS NULL
                FROM identity_audit_events e LEFT JOIN resource_grants g USING (grant_id)
                WHERE :key IN (e.actor_id,e.doc_id,e.kb_id,e.asset_id,g.doc_id,g.kb_id,g.asset_id)
                ORDER BY e.occurred_at
            """), {"key": UUID(key.split("/")[-1])})).all()
    finally:
        await engine.dispose()


async def session(factory, http, store, db):
    token = http.cookies[authentication.COOKIE]
    context = await auth.authenticate(db, token)
    assert context
    return Assets(db, context, token, store)


async def historical_kb_rule(factory, store, http, kb, who, rev, action, effect, *, expiry=None):
    """Seed a historical KB rule while retaining real SQL locks, revisions and audit events."""
    key, target = UUID(kb.split("/")[-1]), UUID(who)
    async with factory() as db:
        api = await session(factory, http, store, db)
        grants = Grants(api)
        async with api.transaction(target):
            assert await db.scalar(text("SELECT current_database()")) == "cdp_v5_s6_check"
            row = await grants.library(key, "grant")
            spec = None if effect == "revoke" else (effect, expiry)
            await grants._apply(row, "kb_id", key, target, {action: spec}, rev)
            return row.rev


@integration
async def test_grant_scope_duplicate_replay_and_pagination(factory, store):
    async with kb_manager(factory, store) as (a, owner, _), actor(factory, store) as (b, peer, _):
        kb = await library(a)
        await member(a, kb, peer)
        data = pdf()
        x, y = accepted(await upload(a, data)), accepted(await upload(b, data))
        secret = document(await attach(a, kb, x, name="restricted", confidential=False))
        docs = kb + "/documents"
        path = docs + "/" + secret
        rules = policy("doc", secret)
        missing = policy("doc", str(uuid4()))
        assert (await b.get(rules)).status_code == 403
        assert (await b.get(missing)).status_code == 404
        visible = await b.get(docs + "?q=restricted&limit=1")
        assert visible.json()["total"] == 1
        assert visible.json()["items"][0]["kb_document_id"] == secret
        assert (await b.get(path)).status_code == 200
        await change(a, rules, owner, 0, "view", status=403)
        await change(a, rules, peer, 0, "grant", status=403)
        await change(a, rules, peer, 0, "process", status=403)
        assert await change(a, rules, peer, 0, "view") == 1
        assert await change(a, rules, peer, 1, "view") == 1
        assert (await b.get(rules)).status_code == 403
        await change(b, rules, owner, 1, "modify", status=403)
        assert (await b.patch(path, json={"rev": 1, "name": "spoof"})).status_code == 403
        assert (await b.get(path)).json()["name"] == "restricted"
        assert (await attach(b, kb, y, "view-only")).status_code == 403
        # A distinct document manager exercises replay and candidate ordering.
        async with kb_manager(factory, store) as (writer, manager_id, _):
            await member(a, kb, manager_id, 1)
            from tests.test_v5_knowledge import deny_reuse
            await deny_reuse(factory, manager_id, secret)
            manager_asset = accepted(await upload(writer, data))
            own = document(await attach(writer, kb, manager_asset, "view-only", confidential=False))
            assert own != secret
            assert (await attach(writer, kb, manager_asset, "selected", selected_id=secret)).status_code == 404
            async with factory.begin() as db:
                await db.execute(text("""UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1
                    WHERE grantee_id=:user AND doc_id=:doc AND action='reuse' AND effect='deny'"""),
                    {"user": UUID(manager_id), "doc": UUID(secret)})
            assert document(await attach(writer, kb, manager_asset, "legitimate", selected_id=secret)) == secret
            assert document(await attach(writer, kb, manager_asset, "order")) == min(own, secret)
            assert await historical_kb_rule(factory, store, a, kb, manager_id, 2, "reuse", "deny") == 3
            assert (await attach(writer, kb, manager_asset, "legitimate", selected_id=secret)).status_code == 404
            assert await historical_kb_rule(factory, store, a, kb, manager_id, 3, "reuse", "revoke") == 4
        assert own != secret
        assert await change(a, rules, peer, 1, "reuse") == 2
        assert (await attach(b, kb, y, "legitimate", selected_id=secret)).status_code == 403
        for offset, target in enumerate(sorted([own, secret])):
            page = (await b.get(docs, params={"limit": 1, "offset": offset})).json()
            assert page["total"] == 2 and page["items"] == [(await b.get(docs + "/" + target)).json()]
        assert (await b.get(docs + "?offset=2")).json() == {"items": [], "total": 2}
        await change(a, policy("kb", kb), peer, 4, "reuse", "deny", status=403)
        assert await change(a, rules, peer, 2, "view", "revoke") == 3
        assert await change(a, rules, peer, 3, "view", "revoke") == 3
        # Revoking a redundant explicit document grant does not remove the
        # inherited read; removing KB membership does.
        assert (await b.get(docs + "?q=restricted")).json()["total"] == 1
        removed = await a.put(f"{kb}/members/{peer}", json={"rev": 4, "actions": []})
        assert removed.status_code == 200 and removed.json()["rev"] == 5
        assert (await attach(b, kb, y, "legitimate", selected_id=secret)).status_code == 404
        assert (await b.get(docs + "?q=restricted")).status_code == 404
        assert (await b.get(docs + "?limit=1")).status_code == 404
        assert (await b.get(path)).content == (await b.get(docs + "/" + str(uuid4()))).content
        assert await totals(factory, kb) == (2, 4, 2, 4)
        events = await ledger(secret)
        assert (owner, "policy.revoke", "revoke", "view", "allow", False) in events
        assert sum(r[1] == "policy.allow" for r in events) == 2


@integration
async def test_asset_actions_legacy_and_stream_revocation(factory, store, monkeypatch):
    async with actor(factory, store) as (a, owner, _), kb_manager(factory, store) as (b, peer, _):
        kb = await library(b)
        x = accepted(await upload(a, pdf() + bytes(1300000)))
        path, rules = PRIVATE + "/" + x, policy("asset", x)
        temporary = accepted(await upload(a, pdf(), "temp", expires_at=(
            datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()))
        await change(a, policy("asset", temporary), peer, 0, "view", status=404)
        await change(a, rules, peer, 0, "view")
        assert (await b.get(path)).status_code == 200 and (await b.get(PRIVATE + "/history")).json() == []
        assert (await b.get(path + "/download")).status_code == 403
        assert (await attach(b, kb, x)).status_code == 403
        assert (await b.post(path + "/promote")).status_code == 403
        await change(a, rules, peer, 1, "use")
        doc = document(await attach(b, kb, x))
        info = await row(factory, x)
        for invalid in (str(info.content_id), info.sha256.hex(), info.object_key):
            assert (await b.get(PRIVATE + "/" + invalid)).status_code == 404
        from fastapi import FastAPI
        from httpx import ASGITransport, AsyncClient
        app = FastAPI()
        app.dependency_overrides.update(b._transport.app.dependency_overrides)
        for router in (library_documents.router, library_documents.kb_router):
            app.include_router(router, prefix="/api/v1")
        async with AsyncClient(transport=ASGITransport(app=app), base_url="https://legacy.test") as legacy:
            assert (await legacy.get("/api/v1/documents/" + doc)).status_code == 404
            assert (await legacy.get("/api/v1/knowledge-bases/" + kb.split("/")[-1] + "/documents")).status_code == 404
        await change(a, rules, peer, 2, "download")
        segment, sent = Assets.segment, []

        async def revoke(self, *args):
            result = await segment(self, *args)
            sent.append(result)
            if len(sent) == 1:
                # This also revokes the prior allow. Deny must cover the inherited path.
                assert await change(a, rules, peer, 3, "view", "deny") == 4
            return result

        monkeypatch.setattr(Assets, "segment", revoke)
        with pytest.raises(RuntimeError, match="Download interrupted"):
            await b.get(path + "/download")
        assert sent == [True] and (await row(factory, x)).protections == 2
        assert (await b.get(PRIVATE + "?limit=1")).json() == {"items": [], "total": 0}
        assert (await b.get(path + "/download")).status_code == 404
        assert (await attach(b, kb, x)).status_code == 404
        assert (await b.get(kb + "/documents/" + doc)).status_code == 200
        assert await change(a, rules, peer, 4, "view", "revoke") == 5
        assert (await b.get(path)).status_code == 200


@integration
async def test_admin_session_and_internal_boundary(factory, store, monkeypatch, management_store, caplog):
    async with kb_manager(factory, store) as (a, owner, _), actor(factory, store) as (b, peer, _):
        kb = await library(a)
        doc = document(await attach(a, kb, accepted(await upload(a, pdf()))))
        path = kb + "/documents/" + doc
        monkeypatch.setenv("CDP_MODEL_ADMIN_ID", "test-operator")
        operator = secrets.token_urlsafe(36)
        monkeypatch.setenv("CDP_MODEL_ADMIN_TOKEN", operator)
        origin = b.headers.pop("Origin")
        assert (await b.post(ADMIN, json={"token": operator}, headers={"Sec-Fetch-Site": "same-origin"})).is_success
        assert (await b.get(ADMIN)).json()["authenticated"]
        b.headers["Origin"] = origin
        assert (await b.get(path)).status_code == 404
        async with factory() as db:
            svc = await session(factory, b, store, db)
            async with svc.transaction():
                for action in ("view", "preview", "history", "download", "process", "search", "invented"):
                    assert not (await svc.authorize("doc", UUID(doc), action)).allowed
                assert not (await svc.authorize("content", UUID(doc), "view")).allowed
            forged = Assets(db, PrincipalContext(UUID(owner), 0), svc.token, store)
            with pytest.raises(Unauthorized):
                async with forged.transaction():
                    pytest.fail("unverified principal")
            assert (await b.post(LOGOUT)).status_code == 204
            with pytest.raises(Unauthorized):
                async with svc.transaction():
                    pytest.fail("stale session")
        assert (await b.get(path)).status_code == 401
        assert "resource.authentication.denied" in caplog.text and operator not in caplog.text
        assert any(e[2] == "deny" for e in await ledger(peer))
        async with factory() as db:
            svc = await session(factory, a, store, db)
            async with svc.transaction():
                result = await svc.authorize("doc", UUID(doc), "view")
                assert result.allowed and result.epochs == (0, 0)
                assert not (await svc.authorize("doc", UUID(doc), "view", epoch=(99, 0))).allowed
                assert (await svc.authorize("doc", UUID(doc), "history")).allowed
                assert (await svc.authorize("doc", UUID(doc), "process")).allowed
            async with factory.begin() as db:
                await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
                    VALUES(gen_random_uuid(),:u,:d,'process','deny')"""), {"u": UUID(owner), "d": UUID(doc)})
            async with svc.transaction():
                assert not (await svc.authorize("doc", UUID(doc), "process")).allowed


@integration
async def test_grant_races_and_rollback(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, owner, _), actor(factory, store) as (b, peer, _):
        kb = await library(a)
        path = policy("kb", kb)
        original = Grants._apply
        await change(a, path, peer, 0, "view", status=403)

        async def membership(rev, effect, status):
            response = await a.put(f"{kb}/members/{peer}", json={
                "rev": rev, "actions": ["view"] if effect == "allow" else [],
            })
            assert response.status_code == status, response.text
            if status == 200:
                return response.json()["rev"]

        async def race(effect1, effect2, rev):
            inside = asyncio.Event()
            async def hold(self, *args):
                await original(self, *args)
                if not inside.is_set():
                    inside.set()
                    await blocked(self.db)

            with monkeypatch.context() as patch:
                patch.setattr(Grants, "_apply", hold)
                task = asyncio.create_task(membership(rev, effect1, 200))
                await asyncio.wait_for(inside.wait(), 6)
                other = asyncio.create_task(membership(rev, effect2, 409))
                assert await asyncio.wait_for(task, 8) == rev + 1
                await asyncio.wait_for(other, 8)
        await race("allow", "allow", 0)
        assert (await b.get(kb)).status_code == 200
        await race("revoke", "allow", 1)
        assert (await b.get(kb)).status_code == 404
        audit = repository.audit

        async def fault(db, actor_id, action, **kwargs):
            await audit(db, actor_id, action, **kwargs)
            if action == "policy.allow":
                await db.execute(text("SELECT 1/0"))

        with monkeypatch.context() as patch:
            patch.setattr(repository, "audit", fault)
            await membership(2, "allow", 503)
        assert (await a.get(path)).status_code == 403
        assert (await a.get(kb)).json()["rev"] == 2
        assert peer not in {row["grantee_id"] for row in (await a.get(kb + "/members")).json()}
        assert (await b.get(kb)).status_code == 404
        events = await ledger(kb)
        assert sorted((e[1], e[3]) for e in events if e[1] in ("policy.allow", "policy.revoke")) == [
            ("policy.allow", "add"), ("policy.allow", "view"),
            ("policy.revoke", "add"), ("policy.revoke", "view"),
        ]
        assert any(e[2] == "deny" for e in await ledger(owner))
        async with factory() as db:
            assert (await db.execute(text("SELECT policy_epoch,rev FROM v5_knowledge_bases WHERE kb_id=:k"),
                                     {"k": kb.split("/")[-1]})).one() == (2, 2)


@integration
async def test_revoke_then_admit_and_expiry_after_lock(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _), kb_manager(factory, store) as (b, peer, name):
        asset = accepted(await upload(b, pdf()))
        for case in ("revoke", "expiry", "disable"):
            kb = await library(a, case)
            await member(a, kb, peer)
            prepared, proceed = asyncio.Event(), asyncio.Event()
            original = Assets.transaction

            @asynccontextmanager
            async def pause(self, *args):
                async with original(self, *args):
                    yield
                if str(self.owner) == peer and not prepared.is_set():
                    prepared.set()
                    await asyncio.wait_for(proceed.wait(), 8)

            with monkeypatch.context() as patch:
                patch.setattr(Assets, "transaction", pause)
                task = asyncio.create_task(attach(b, kb, asset))
                await asyncio.wait_for(prepared.wait(), 6)
                if case == "revoke":
                    apply = Grants._apply

                    async def revoke(self, *args):
                        await apply(self, *args)
                        proceed.set()
                        await blocked(self.db)

                    patch.setattr(Grants, "_apply", revoke)
                    await historical_kb_rule(factory, store, a, kb, peer, 1, "add", "deny")
                elif case == "expiry":
                    async with factory() as db:
                        deadline = await db.scalar(text("SELECT clock_timestamp()+interval '1.6 seconds'"))
                    await historical_kb_rule(factory, store, a, kb, peer, 1, "view", "allow", expiry=deadline)
                    async with factory.begin() as holder:
                        await holder.execute(text("SELECT 1 FROM assets WHERE asset_id=:x FOR UPDATE"), {"x": asset})
                        proceed.set()
                        await blocked(holder)
                        assert await holder.scalar(text("SELECT clock_timestamp()")) < deadline
                        await holder.execute(text("SELECT pg_sleep(greatest(0,extract(epoch from "
                                                  "(cast(:t as timestamptz)-clock_timestamp()))+0.05))"),
                                             {"t": deadline})
                else:
                    from app.repositories.identity import IdentityRepository
                    rotate = IdentityRepository.rotate

                    async def disabling(repo, user):
                        await rotate(repo, user)
                        proceed.set()
                        await blocked(repo.db)

                    patch.setattr(IdentityRepository, "rotate", disabling)
                    await call(factory, auth.manage, "disable", name)
                result = await asyncio.wait_for(task, 8)
                assert result.status_code == {"disable": 401, "revoke": 403, "expiry": 404}[case]
            assert await totals(factory, kb) == (0, 0, 0, 0)
            assert (await row(factory, asset)).protections == 1
            assert not any(e[1] == "doc.attach" for e in await ledger(peer))


@integration
async def test_reclassification_and_revocation_before_dispatch(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _), actor(factory, store) as (b, peer, _):
        kb = await library(a)
        await member(a, kb, peer)
        doc = document(await attach(a, kb, accepted(await upload(a, pdf())), confidential=False))
        path = kb + "/documents/" + doc
        rules = policy("doc", doc)
        await change(a, rules, peer, 0, "view")
        assert (await b.get(path)).json()["confidential"] is False
        assert (await b.patch(path, json={"rev": 1, "confidential": True})).status_code == 403
        send = Assets.handoff
        log = repository.audit
        for case in ("classify", "revoke"):
            ready, resume = asyncio.Event(), asyncio.Event()

            async def dispatch(self, deliver):
                if str(self.owner) == peer:
                    ready.set()
                    await asyncio.wait_for(resume.wait(), 6)
                await send(self, deliver)

            async def wait_for_reader(db, actor_id, action, **kwargs):
                await log(db, actor_id, action, **kwargs)
                if action in ("doc.confidential", "policy.change"):
                    resume.set()
                    await blocked(db)

            with monkeypatch.context() as patch:
                patch.setattr(Assets, "handoff", dispatch)
                patch.setattr(repository, "audit", wait_for_reader)
                task = asyncio.create_task(b.get(path if case == "classify" else kb + "/documents?limit=1"))
                await asyncio.wait_for(ready.wait(), 6)
                if case == "classify":
                    assert (await a.patch(path, json={"rev": 1, "confidential": True})).status_code == 200
                else:
                    assert await change(a, rules, peer, 2, "view", "deny") == 3
                result = await asyncio.wait_for(task, 6)
                assert result.status_code == 404 and doc not in result.text
            if case == "classify":
                # Explicit document grants cannot override a confidential reclassification.
                assert (await b.get(path)).status_code == 404
                from tests.test_phase2_knowledge_permissions import set_confidential
                await set_confidential(factory, UUID(peer))
                assert (await b.get(path)).json()["confidential"] is True
        assert (await b.get(path)).status_code == 404
        assert (await b.get(kb + "/documents?limit=1")).json() == {"items": [], "total": 0}
        events = await ledger(doc)
        assert sum(e[1] == "doc.confidential" for e in events) == 1
        assert sum(e[1] == "policy.revoke" for e in events) == 1
        assert sum(e[1] == "resource.handoff" and e[2] == "deny" for e in await ledger(peer)) == 2


@integration
async def test_create_without_reuse_then_write_wins_before_revoke(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _), kb_manager(factory, store) as (b, peer, _):
        kb = await library(a)
        await member(a, kb, peer)
        await historical_kb_rule(factory, store, a, kb, peer, 1, "reuse", "deny")
        asset = accepted(await upload(b, pdf()))
        one = document(await attach(b, kb, asset, "new"))
        two = document(await attach(b, kb, asset, "independent"))
        assert one != two
        assert (await attach(b, kb, asset, "explicit", selected_id=one)).status_code == 404
        await historical_kb_rule(factory, store, a, kb, peer, 2, "reuse", "revoke")
        prepared, revoked = asyncio.Event(), asyncio.Event()
        audit, send = repository.audit, Assets.handoff

        async def hold(db, actor_id, action, **kwargs):
            await audit(db, actor_id, action, **kwargs)
            if action == "doc.attach":
                prepared.set()
                await blocked(db)

        async def pending(self, deliver):
            if str(self.owner) == peer:
                await asyncio.wait_for(revoked.wait(), 8)
            await send(self, deliver)

        with monkeypatch.context() as patch:
            patch.setattr(repository, "audit", hold)
            patch.setattr(Assets, "handoff", pending)
            task = asyncio.create_task(attach(b, kb, asset, "write-first", selected_id=one))
            await asyncio.wait_for(prepared.wait(), 6)
            assert await historical_kb_rule(factory, store, a, kb, peer, 3, "add", "deny") == 4
            revoked.set()
            response = await asyncio.wait_for(task, 6)
        assert response.status_code == 404 and one not in response.text
        assert (await attach(b, kb, asset, "write-first", selected_id=one)).status_code == 403
        assert await totals(factory, kb) == (2, 3, 2, 3)
        assert sum(e[1] == "doc.attach" and e[2] == "allow" for e in await ledger(one)) == 2
        assert any(e[1] == "resource.handoff" and e[2] == "deny" for e in await ledger(peer))
        assert any(e[1] == "policy.revoke" and e[3] == "add" for e in await ledger(kb))


@integration
async def test_add_vs_reuse_authorization_matrix(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _), kb_manager(factory, store) as (b, peer, _):
        kb = await library(a)
        await member(a, kb, peer)
        data = pdf()
        x, y = accepted(await upload(a, data)), accepted(await upload(b, data))
        secret = document(await attach(a, kb, x, "secret-create", name="secret title"))
        # 1. KB deny reuse + valid add: hidden doc triggers independent create; create replay works; reuse denied.
        rev = await historical_kb_rule(factory, store, a, kb, peer, 1, "reuse", "deny")
        first = await attach(b, kb, y, "create-1", name="mine")
        one = document(first)
        assert one != secret and secret not in first.text and "secret title" not in first.text
        missing = await attach(b, kb, y, "missing-sel", selected_id=str(uuid4()))
        hidden_sel = await attach(b, kb, y, "hidden-sel", selected_id=secret)
        assert hidden_sel.status_code == missing.status_code == 404 and hidden_sel.content == missing.content
        assert (await attach(b, kb, y, "own-sel", selected_id=one)).status_code == 404
        # Idempotent replay of a CREATE succeeds while KB deny reuse is active, creating no duplicates.
        replay_create = await attach(b, kb, y, "create-1", name="mine")
        assert replay_create.status_code == 202 and replay_create.json() == first.json()
        two = document(await attach(b, kb, y, "create-2", name="second"))
        assert len({secret, one, two}) == 3
        assert await totals(factory, kb) == (3, 3, 3, 3)
        # 2. Allow reuse, then test doc-level and KB-level deny reuse on reuse replay vs create replay.
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "reuse", "revoke")
        s_rev = await change(a, policy("doc", secret), peer, 0, "view")
        s_rev = await change(a, policy("doc", secret), peer, s_rev, "reuse")
        assert document(await attach(b, kb, y, "auto-reuse")) == min(secret, one, two)
        assert document(await attach(b, kb, y, "explicit-reuse", selected_id=secret)) == secret
        s_rev = await change(a, policy("doc", secret), peer, s_rev, "reuse", "deny")
        assert (await attach(b, kb, y, "explicit-reuse", selected_id=secret)).status_code == 404
        assert (await attach(b, kb, y, "explicit-after-deny", selected_id=secret)).status_code == 404
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "reuse", "deny")
        assert (await attach(b, kb, y, "auto-reuse")).status_code == 404
        assert (await attach(b, kb, y, "create-1", name="mine")).json() == first.json()
        # 3. Explicit KB deny add blocks creation and replay (403 while KB visible; 404 when KB view denied).
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "add", "deny")
        assert (await attach(b, kb, y, "blocked-create")).status_code == 403
        assert (await attach(b, kb, y, "create-1", name="mine")).status_code == 403
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "view", "deny")
        assert (await attach(b, kb, y, "blocked-hidden")).status_code == 404
        # 4. Pre-send handoff matches the actual action: KB deny reuse does not block a committed create,
        #    but does block a committed reuse before dispatch.
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "view", "allow")
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "add", "allow")
        rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "reuse", "revoke")
        fresh_asset = accepted(await upload(b, pdf(), "fresh-pdf"))
        send = Assets.handoff
        for mode, key, extra in (("create", "handoff-create", {}), ("reuse", "handoff-reuse", {"selected_id": None})):
            ready, denied = asyncio.Event(), asyncio.Event()
            if mode == "reuse":
                extra = {"selected_id": three}

            async def pause_handoff(self, deliver):
                if str(self.owner) == peer and not ready.is_set():
                    ready.set()
                    await asyncio.wait_for(denied.wait(), 8)
                await send(self, deliver)

            with monkeypatch.context() as patch:
                patch.setattr(Assets, "handoff", pause_handoff)
                task = asyncio.create_task(attach(b, kb, fresh_asset, key, **extra))
                await asyncio.wait_for(ready.wait(), 6)
                rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "reuse", "deny")
                denied.set()
                resp = await asyncio.wait_for(task, 6)
            if mode == "create":
                three = document(resp)
                rev = await historical_kb_rule(factory, store, a, kb, peer, rev, "reuse", "revoke")
            else:
                assert resp.status_code == 404 and three not in resp.text


@integration
async def test_admit_commits_before_revoke_then_handoff_rechecks(factory, store, monkeypatch):
    async with kb_manager(factory, store) as (a, _, _), kb_manager(factory, store) as (b, peer, _):
        kb = await library(a)
        kb_uuid = UUID(kb.split("/")[-1])
        await member(a, kb, peer)
        asset = accepted(await upload(b, pdf()))
        holding, admit_committed, revoke_committed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        audit, send = repository.audit, Assets.handoff
        handoff_saw_revoked = False

        async def hold_admit_lock(db, actor_id, action, **kwargs):
            await audit(db, actor_id, action, **kwargs)
            if action == "doc.attach" and str(actor_id) == peer and not holding.is_set():
                holding.set()
                # Wait until revocation is genuinely blocked on this transaction's PG row lock.
                await blocked(db)

        async def pause_before_handoff(self, deliver):
            nonlocal handoff_saw_revoked
            if str(self.owner) == peer and not admit_committed.is_set():
                assert not self.db.in_transaction()
                admit_committed.set()
                await asyncio.wait_for(revoke_committed.wait(), 8)
                handoff_saw_revoked = revoke_committed.is_set()
            await send(self, deliver)

        with monkeypatch.context() as patch:
            patch.setattr(repository, "audit", hold_admit_lock)
            patch.setattr(Assets, "handoff", pause_before_handoff)
            admit_task = asyncio.create_task(attach(b, kb, asset, "admit-first", name="race-doc"))
            await asyncio.wait_for(holding.wait(), 6)
            revoke_task = asyncio.create_task(historical_kb_rule(factory, store, a, kb, peer, 1, "add", "deny"))
            await asyncio.wait_for(admit_committed.wait(), 8)
            assert await asyncio.wait_for(revoke_task, 8) == 2
            # Verify both commits are durable in PG BEFORE releasing pre-send handoff.
            async with factory() as db:
                await db.execute(text("SET TRANSACTION READ ONLY"))
                await db.execute(text("SET LOCAL lock_timeout='4s'"))
                await db.execute(text("SET LOCAL statement_timeout='5s'"))
                committed_doc, committed_name, committed_state = (await db.execute(text(
                    "SELECT kb_document_id::text, name, state FROM kb_documents WHERE kb_id=:k"
                ), {"k": kb_uuid})).one()
                committed_batch = (await db.execute(text(
                    "SELECT batch_id::text FROM occurrences WHERE doc_id=:d"
                ), {"d": UUID(committed_doc)})).scalar_one()
                kb_state = (await db.execute(text(
                    "SELECT rev, policy_epoch FROM v5_knowledge_bases WHERE kb_id=:k"
                ), {"k": kb_uuid})).one()
            assert committed_name == "race-doc" and committed_state == "active"
            assert kb_state == (2, 2)
            assert await totals(factory, kb) == (1, 1, 1, 1)
            revoke_committed.set()
            response = await asyncio.wait_for(admit_task, 8)

        # Pre-send recheck ran after revocation commit and denied disclosure uniformly.
        assert handoff_saw_revoked
        assert response.status_code == 404 and response.json() == {"detail": "NOT_FOUND"}
        assert response.headers["cache-control"] == "no-store"
        assert committed_doc not in response.text and committed_batch not in response.text

        # Committed business state remains intact and consistent (never rolled back on handoff denial).
        assert await totals(factory, kb) == (1, 1, 1, 1)
        assert (await row(factory, asset)).protections == 2
        assert (await b.get(kb + "/documents/" + committed_doc)).json()["name"] == "race-doc"

        # Chronological audit proof via independent read-only verifier:
        # doc.attach (allow) <= policy.revoke (add) <= resource.handoff (deny).
        engine = audit_engine()
        try:
            async with engine.connect() as db:
                await db.execute(text("SET TRANSACTION READ ONLY"))
                await db.execute(text("SET LOCAL lock_timeout='4s'"))
                await db.execute(text("SET LOCAL statement_timeout='5s'"))
                await v5.identity(db, v5.V5_MIGRATOR, validation=True)
                t_attach = await db.scalar(text(
                    "SELECT occurred_at FROM identity_audit_events "
                    "WHERE doc_id=:d AND action='doc.attach' AND outcome='allow'"
                ), {"d": UUID(committed_doc)})
                t_revoke = await db.scalar(text(
                    "SELECT e.occurred_at FROM identity_audit_events e JOIN resource_grants g USING (grant_id) "
                    "WHERE g.kb_id=:k AND g.grantee_id=:u AND g.action='add' AND e.action='policy.revoke'"
                ), {"k": kb_uuid, "u": UUID(peer)})
                t_handoff = await db.scalar(text(
                    "SELECT occurred_at FROM identity_audit_events "
                    "WHERE actor_id=:u AND action='resource.handoff' AND outcome='deny' ORDER BY occurred_at DESC LIMIT 1"
                ), {"u": UUID(peer)})
        finally:
            await engine.dispose()
        assert t_attach is not None and t_revoke is not None and t_handoff is not None
        assert t_attach <= t_revoke <= t_handoff

        # Post-revocation requests (both replay and fresh) cannot use the revoked add grant.
        replay_after = await attach(b, kb, asset, "admit-first", name="race-doc")
        assert replay_after.status_code == 403 and committed_doc not in replay_after.text
        assert (await attach(b, kb, asset, "after-revoke", name="second")).status_code == 403
        assert await historical_kb_rule(factory, store, a, kb, peer, 2, "view", "revoke") == 3
        assert (await attach(b, kb, asset, "admit-first", name="race-doc")).status_code == 404
        assert (await attach(b, kb, asset, "after-view-revoke", name="third")).status_code == 404
        assert (await b.get(kb + "/documents/" + committed_doc)).status_code == 404
        assert await totals(factory, kb) == (1, 1, 1, 1)
        assert (await row(factory, asset)).protections == 2

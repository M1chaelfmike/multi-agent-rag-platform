"""Only the explicitly selected validation database. Every HTTP principal comes from real login."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import uuid4

import pytest
from sqlalchemy import event, text
from time import monotonic
from sqlalchemy.exc import DBAPIError

from app.api import authentication, private_assets as api
from app.db import bootstrap_postgres as pg
from app.repositories import assets as repo
from app.services.asset_storage import BLOCK, LocalOriginals, Manifest, InvalidUpload
from app.services import private_assets as service
from tests.test_v5_identity import HEADERS, LOGIN, account, call, client, integration
from tests.test_v5_identity import service as auth

ROOT = "/api/v1/private-assets"


def pdf():
    return b"%PDF-1.7\n" + uuid4().bytes + b"\n%%EOF"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(authentication, "_window", authentication.LoginWindow())
    return LocalOriginals(tmp_path / "private", 4 * 1024**2)


@asynccontextmanager
async def user(factory, store):
    name, password, uid = await account(factory)
    async with client(factory) as http:
        app = http._transport.app
        app.include_router(api.router, prefix="/api/v1")
        app.dependency_overrides[api.storage] = lambda: store
        http.headers.update(HEADERS)
        result = await http.post(LOGIN, json={"subject": name, "password": password.get_secret_value()})
        assert result.status_code == 204
        yield http, uid, name


async def upload(http, data, key="request", name="sample.pdf", **params):
    return await http.post(ROOT, content=data, params=dict(name=name, **params),
                           headers={"Content-Type": "application/pdf", "Idempotency-Key": key})


def accepted(response):
    assert response.status_code == 202, response.text
    assert response.headers["cache-control"] == "no-store"
    assert set(response.json()) == {"batch_id", "asset_id"}
    return response.json()["asset_id"]


async def row(factory, asset):
    async with factory() as db:
        return (await db.execute(text("""
            SELECT a.owner_id,a.state,a.ephemeral,a.policy_epoch,a.rev,a.content_id,c.sha256,c.state AS physical,
                   o.object_key,o.generation,o.state AS object_state,
                   (SELECT count(*) FROM pins p WHERE p.object_id=o.object_id AND released_at IS NULL) AS protections,
                   (SELECT count(*) FROM cleanups x WHERE x.object_id=o.object_id AND phase='grace') AS candidates
            FROM assets a JOIN contents c USING(content_id) JOIN stored_objects o USING(object_id,generation)
            WHERE asset_id=:id"""), {"id": asset})).one()


async def due(factory, asset):
    async with factory.begin() as db:
        await db.execute(text("UPDATE assets SET expires_at=clock_timestamp()-interval '1 second' "
                              "WHERE asset_id=:id AND ephemeral"), {"id": asset})


def test_chain_and_local_stream(store):
    head, fingerprints = pg.schema_contract()
    assert head == max(fingerprints) and len(fingerprints) == int(head.split("_")[1])
    assert fingerprints["20261214_0023"] == "5fb0d18b082a85b205ceaba7a8db6420377426e530c27a85043dfab3753cde76"
    assert fingerprints["20261213_0021"] == fingerprints["20261213_0020"] == "7327b92e587db43c58a5ef382e0c2636808d01fee9e15f4bd67064704e674ee3"
    assert fingerprints["20261213_0019"] == "3d7d950bb94559fa739bb25b96d61d3e5c4d09a968cc4cd872c6c47409b11f78"
    assert fingerprints["20261213_0018"] == "400d9ea6afe1776f133602378d21f2020f1d13b541e3dacc5f68d932b2d11e57"

    async def test():
        data = pdf() + bytes(2 * 1024**2)

        async def chunks():
            for start in range(0, len(data), BLOCK):
                yield data[start:start + BLOCK]

        async with store.stage(chunks()) as staged:
            assert staged.checksum == sha256(data).digest()
            m = Manifest(uuid4(), 1, staged.checksum, len(data))
            store.publish(staged, m)
            with pytest.raises(FileExistsError):
                store.publish(staged, m)
            assert len(store.verify(m, staged).blocks) == 33
        store.limit = len(data) - 1
        with pytest.raises(InvalidUpload):
            async with store.stage(chunks()):
                pytest.fail("over limit accepted")
        assert not list(store.directory("staging").iterdir())

    asyncio.run(test())


@integration
async def test_real_auth_scope_history_download_and_replay(factory, store):
    async with user(factory, store) as (a, owner, name), user(factory, store) as (b, other, _):
        data = pdf()
        assert (await upload(a, data, owner_id=str(other))).status_code == 400
        assert (await upload(a, data, name="../bad.pdf")).status_code == 400
        assert (await upload(a, b"not pdf")).status_code == 400
        a.headers.update({"X-Owner-Id": str(other), "X-Role": "admin"})
        first = await upload(a, data)
        asset = accepted(first)
        url, batch = ROOT + "/" + asset, first.json()["batch_id"]
        obj = await row(factory, asset)
        assert obj.owner_id == owner and obj.sha256 == sha256(data).digest()
        assert (await a.get(url + "/download")).content == data
        assert (await a.get(url)).json()["name"] == "sample.pdf"
        assert (await upload(a, data)).json() == first.json()
        again = await upload(a, data, "new", name="other.pdf")
        assert accepted(again) == asset and again.json()["batch_id"] != batch
        assert (await upload(a, pdf())).status_code == 409
        assert (await upload(a, data, name="other.pdf")).status_code == 409
        assert len((await a.get(ROOT + "/history")).json()) == 2
        assert (await a.get(ROOT + "/history/" + batch)).json() == first.json()
        missing = await b.get(ROOT + "/" + str(uuid4()))
        for key in [asset, asset + "/download", str(obj.content_id), obj.sha256.hex(), obj.object_key,
                    "history/" + batch, "history/" + str(uuid4())]:
            denied = await b.get(ROOT + "/" + key)
            assert denied.status_code == missing.status_code == 404 and denied.content == missing.content
        assert (await b.post(url + "/promote")).status_code == 404
        assert (await b.get(ROOT)).json() == (await b.get(ROOT + "/history")).json() == []
        for data_b in [data, pdf()]:
            result = await upload(b, data_b, sha256(data_b).hexdigest())
            second = accepted(result)
            assert second != asset and len(result.content) == len(first.content)
            physical = await row(factory, second)
            assert (physical.content_id == obj.content_id) == (data_b == data)
            assert physical.owner_id == other
        assert (await row(factory, asset)).protections == 2
        assert len(list(store.directory("originals").iterdir())) == 2
        await call(factory, auth.manage, "disable", name)
        assert (await a.get(url)).status_code == (await upload(a, data)).status_code == 401
        b.cookies.clear()
        assert (await b.get(url)).status_code == 401


@integration
async def test_expiry_promotion_last_release_and_reactivation(factory, store):
    async with user(factory, store) as (a, _, _), user(factory, store) as (b, _, _):
        data = pdf()
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        assert (await upload(a, data, expires_at="2020-01-01T00:00:00Z")).status_code == 400
        one = accepted(await upload(a, data, expires_at=future))
        url = ROOT + "/" + one
        assert (await b.get(url)).status_code == 404
        two = accepted(await upload(b, data, expires_at=future))
        original = await row(factory, one)
        assert original.ephemeral and original.protections == 2
        await due(factory, one)
        assert (await upload(a, data, expires_at=future)).status_code == 404
        assert (await a.get(url + "/download")).status_code == (await a.post(url + "/promote")).status_code == 404
        expired = await row(factory, one)
        assert (expired.state, expired.policy_epoch, expired.protections, expired.candidates) == ("expired", 1, 1, 0)
        assert (await b.get(ROOT + "/" + two + "/download")).content == data
        await due(factory, two)
        assert (await b.get(ROOT + "/" + two)).status_code == 404
        last = await row(factory, two)
        assert (last.physical, last.object_state, last.protections, last.candidates) == ("marked", "marked", 0, 1)
        new = accepted(await upload(a, data, "fresh", expires_at=future))
        assert new != one and accepted(await upload(a, data, "no-promotion")) == new
        assert (await row(factory, new)).ephemeral
        assert (await a.post(ROOT + "/" + new + "/promote")).json()["expires_at"] is None
        saved = await row(factory, new)
        assert (saved.ephemeral, saved.rev, saved.generation, saved.candidates, saved.physical, saved.protections) == (
            False, 1, original.generation, 0, "verified", 1)
        assert len(list(store.directory("originals").iterdir())) == 1


@integration
async def test_real_transactions_and_partial_unique_conflict(factory, store, monkeypatch):
    async with user(factory, store) as (a, _, _), user(factory, store) as (b, _, _):
        original, resolve = repo.register, service.resolve_context
        cross, same = asyncio.Barrier(2), asyncio.Barrier(2)
        seen, losses = set(), []

        async def rendezvous(db, barrier):
            pid, tx = (await db.execute(text("SELECT pg_backend_pid(),txid_current()"))).one()
            seen.add((pid, tx))
            await asyncio.wait_for(barrier.wait(), timeout=4)

        async def compete(db, staged):
            await rendezvous(db, cross)
            try:
                return await original(db, staged)
            except repo.RetryRegistration:
                losses.append(1)
                raise

        monkeypatch.setattr(repo, "register", compete)
        shared = pdf()
        results = await asyncio.gather(upload(a, shared), upload(b, shared))
        x, y = map(accepted, results)
        assert len({p for p, _ in seen}) == len({t for _, t in seen}) == 2 and losses == [1]
        assert x != y and (await row(factory, x)).generation == (await row(factory, y)).generation
        assert len(list(store.directory("originals").iterdir())) == 1
        seen.clear()
        monkeypatch.setattr(repo, "register", original)

        async def synchronize(db, token, **kwargs):
            db.info["checks"] = db.info.get("checks", 0) + 1
            if db.info["checks"] == 3:  # first statement in TX1, before taking the same principal lock
                await rendezvous(db, same)
            return await resolve(db, token, **kwargs)

        monkeypatch.setattr(service, "resolve_context", synchronize)
        data = pdf()
        r, s = await asyncio.gather(upload(a, data, "same"), upload(a, data, "same"))
        assert accepted(r) == accepted(s) and r.json() == s.json()
        assert len({p for p, _ in seen}) == len({t for _, t in seen}) == 2
        monkeypatch.setattr(service, "resolve_context", resolve)
        assert (await upload(a, shared, "same")).status_code == 409
        assert len((await a.get(ROOT + "/history")).json()) == 2


@integration
async def test_integrity_and_rollback(factory, store, monkeypatch):
    async with user(factory, store) as (a, _, _):
        data = pdf()
        original = store.publish
        for after in (False, True):
            def fault(staged, manifest):
                if after:
                    original(staged, manifest)
                    raise DBAPIError(None, None, RuntimeError(), False)
                raise OSError("private path")
            monkeypatch.setattr(store, "publish", fault)
            result = await upload(a, data)
            assert result.status_code == 503 and "private path" not in result.text
            assert (await a.get(ROOT + "/history")).json() == []
            assert len(list(store.directory("originals").iterdir())) == int(after)
            assert not list(store.directory("staging").iterdir())
        monkeypatch.setattr(store, "publish", original)
        asset = accepted(await upload(a, data))
        obj = await row(factory, asset)
        path = store.directory("originals") / obj.object_key
        for damaged in (True, False):
            if damaged:
                path.write_bytes(bytes(len(data)))
            else:
                path.unlink()
            for result in (await upload(a, data), await upload(a, data, "again"),
                           await a.get(ROOT + "/" + asset + "/download")):
                assert result.status_code == 503 and obj.object_key not in result.text
        assert (await row(factory, asset)).protections == 1
        assert len((await a.get(ROOT + "/history")).json()) == 1


@integration
async def test_acl_constraints(factory, store):
    async with user(factory, store) as (a, _, _):
        asset = accepted(await upload(a, pdf()))
        async with factory() as db:
            for sql, state in [
                ("UPDATE contents SET sha256=NULL", "42501"),
                ("UPDATE assets SET owner_id=gen_random_uuid()", "42501"),
                ("UPDATE stored_objects SET object_key='x'", "42501"),
                ("DELETE FROM assets", "42501"),
                ("UPDATE alembic_version SET version_num='x'", "42501"),
                ("CREATE TABLE unauthorized(id int)", "42501"),
                ("UPDATE assets SET ephemeral=true WHERE asset_id=:id", "23514"),
                ("UPDATE assets SET state='expired' WHERE asset_id=:id", "23514"),
                ("INSERT INTO assets(asset_id,owner_id,content_id,name,state) "
                 "SELECT gen_random_uuid(),owner_id,content_id,name,state FROM assets WHERE asset_id=:id", "23505"),
                ("INSERT INTO assets(asset_id,owner_id,content_id,name,state) "
                 "SELECT gen_random_uuid(),gen_random_uuid(),content_id,name,state FROM assets WHERE asset_id=:id", "23503"),
            ]:
                with pytest.raises(DBAPIError) as error:
                    async with db.begin():
                        await db.execute(text(sql), {"id": asset})
                assert error.value.orig.sqlstate == state


@integration
async def test_commit_boundary_and_interrupted_stream(factory, store, monkeypatch):
    async with user(factory, store) as (a, _, _):
        data = pdf()
        original = service.Assets.transaction
        mode = "abort"

        @asynccontextmanager
        async def fault(self):
            async with original(self):
                yield
                writing = getattr(self, "writing", False)
                if writing and mode == "abort":
                    def fail(session):
                        session.execute(text("SELECT 1/0"))
                    event.listen(self.db.sync_session, "before_commit", fail, once=True)
            if writing and mode == "lost":
                raise TimeoutError  # committed, but the acknowledgement was lost

        accept = service.Assets._accept

        async def flagged(self, *args):
            self.writing = True
            try:
                return await accept(self, *args)
            finally:
                self.writing = False

        monkeypatch.setattr(service.Assets, "_accept", flagged)
        monkeypatch.setattr(service.Assets, "transaction", fault)
        assert (await upload(a, data)).status_code == 503
        assert (await a.get(ROOT + "/history")).json() == []
        mode = "lost"
        assert (await upload(a, data)).status_code == 503
        mode = "normal"
        recovery = await upload(a, data)
        accepted(recovery)
        assert (await a.get(ROOT + "/history")).json() == [recovery.json()]
        assert len(list(store.directory("originals").iterdir())) == 2

        async def interrupted():
            yield data
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            async with store.stage(interrupted()):
                pytest.fail("incomplete upload")
        assert not list(store.directory("staging").iterdir())


@integration
async def test_promotion_against_expiry_check(factory, store, monkeypatch):
    async with user(factory, store) as (a, _, _):
        resolve = service.resolve_context
        for past in (False, True):
            asset = accepted(await upload(a, pdf(), str(past), expires_at=(
                datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()))
            if past:
                await due(factory, asset)
            barrier, pids = asyncio.Barrier(2), set()

            async def before_lock(db, token, **kwargs):
                if not db.info.get("arrived"):
                    db.info["arrived"] = True
                    pids.add(await db.scalar(text("SELECT pg_backend_pid()")))
                    await asyncio.wait_for(barrier.wait(), timeout=4)
                return await resolve(db, token, **kwargs)

            monkeypatch.setattr(service, "resolve_context", before_lock)
            url = ROOT + "/" + asset
            check, promote = await asyncio.gather(a.get(url), a.post(url + "/promote"))
            monkeypatch.setattr(service, "resolve_context", resolve)
            assert len(pids) == 2
            assert check.status_code == promote.status_code == (404 if past else 200)
            result = await row(factory, asset)
            assert (result.state, result.rev, result.protections) == (
                ("expired", 1, 0) if past else ("active", 1, 1))


@integration
async def test_download_rechecks_after_disable(factory, store, monkeypatch):
    async with user(factory, store) as (a, _, name):
        asset = accepted(await upload(a, pdf() + bytes(2 * BLOCK)))
        segment, sent = service.Assets.segment, []

        async def disable_after_first(self, *args):
            result = await segment(self, *args)
            sent.append(result)
            if len(sent) == 1:
                await call(factory, auth.manage, "disable", name)
            return result

        monkeypatch.setattr(service.Assets, "segment", disable_after_first)
        with pytest.raises(RuntimeError, match="Download interrupted"):
            await a.get(ROOT + "/" + asset + "/download")
        assert sent == [True] and (await row(factory, asset)).protections == 1


@integration
async def test_cold_and_shared_receipts(factory, store):
    async with user(factory, store) as (a, _, _), user(factory, store) as (b, _, _):
        elapsed = [[], []]
        for i in range(3):
            data = pdf()
            for index, http in enumerate((a, b)):
                start = monotonic()
                result = await upload(http, data, str(i))
                elapsed[index].append(round((monotonic() - start) * 1000))
                accepted(result)
                assert len(result.content) == 101
        assert min(map(min, elapsed)) >= 195
        print("cold/shared ms", elapsed)

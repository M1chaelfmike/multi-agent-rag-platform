"""Run only with the private S7.5 fixture relay. No host port is published."""
import asyncio
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
from threading import Thread
from uuid import UUID

import pytest
from pymilvus import MilvusClient

from app.services.dense_build import DenseBuild, construct, seal
from app.services.dense_contract import CoverageError, InvalidDense, SealBlocked
from app.services.dense_milvus import MilvusDense
from app.services.dense_verify import verify
from app.services.parse_bundle import Bundles
from app.services.processing_worker import Lost
from tests.test_s7_3_final_integration import build, sample
from tests.test_s7_4_embeddings import execute
from tests.test_v5_assets import store
from tests.test_v5_processing import sql

SOCKET = "/relay/milvus.sock"


async def _forward(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def _bridge(reader, writer, *, remote=False):
    if remote:
        other, sink = await asyncio.open_connection("milvus-standalone", 19530)
    else:
        other, sink = await asyncio.open_unix_connection(SOCKET)
    await asyncio.gather(_forward(reader, sink), _forward(other, writer), return_exceptions=True)


async def _relay():
    async with await asyncio.start_unix_server(
            lambda r, w: _bridge(r, w, remote=True), SOCKET) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(_relay())


@pytest.fixture
def uri():
    if os.getenv("S75_B") != "1":
        pytest.skip("requires isolated S7.5 relay")
    assert Path(SOCKET).is_socket()
    loop = asyncio.new_event_loop()
    server = loop.run_until_complete(asyncio.start_server(_bridge, "127.0.0.1", 0))
    thread = Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        server.close()
        tasks = asyncio.all_tasks(loop)
        for task in tasks:
            task.cancel()
        if tasks:
            loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        loop.close()


@pytest.mark.asyncio
async def test_recovery(uri, sample, monkeypatch):
    run = sample.test_run_id
    database = "cdp_v5_test_" + UUID(run).hex
    bid = (await build(sample, "chunks")).build_id
    aid = await execute(sample, bid, "-mock")
    owned = {}
    print("fixture", run, bid, aid)
    with closing(MilvusClient(uri=uri, dedicated=True, timeout=30)) as admin:
        assert database not in admin.list_databases()
        admin.create_database(database)
        try:
            with closing(MilvusDense(uri, database, batch_size=2)) as adapter, closing(
                    MilvusClient(uri=uri, db_name=database, dedicated=True, timeout=30)) as client:
                ensure = adapter.ensure

                def track(t):
                    assert t.database == database and t.embedding_id == aid
                    if t.collection not in owned:
                        assert not client.has_collection(t.collection)
                        owned[t.collection] = t.scope
                    ensure(t)

                monkeypatch.setattr(adapter, "ensure", track)
                try:
                    await _exercise(sample, aid, adapter, client, monkeypatch)
                finally:
                    for name in client.list_collections():
                        assert name in owned
                        assert client.describe_collection(name)["description"] == "cdp-dense/1/" + owned[name]
                        client.drop_collection(name)
                    assert client.list_collections() == []
        finally:
            admin.drop_database(database)
            assert database not in admin.list_databases()
            print("database removed", run)


async def _exercise(ctx, aid, adapter, client, monkeypatch):
    service = DenseBuild(ctx.factory, Bundles(ctx.store), adapter)

    async def run(label, attempts=2):
        return await service.execute(kb_id=UUID(ctx.kb.split("/")[-1]), doc_id=ctx.scope.doc,
                                     embedding_id=aid, actor_id=UUID(ctx.uid), service_id=ctx.binding.service,
                                     request_key=ctx.test_run_id + "-" + label, attempts=attempts)

    async def state(label):
        return await sql(ctx, """SELECT r.run_state,r.publish_eligible,r.completed_mask,
            d.display_version_id,s.winner_id FROM v5_runs r JOIN v5_stages s USING(run_id)
            JOIN kb_documents d ON d.kb_document_id=r.doc_id WHERE r.doc_id=:doc AND r.request_key=:key""",
            doc=ctx.scope.doc, key=ctx.test_run_id + "-" + label)

    old = await run("old")
    assert old.coverage.ok and old.coverage.actual > 2
    print("baseline rows", old.coverage.actual, "shards", len(old.target.payload.parts))
    failed = []
    for op in ("upsert", "flush", "index"):
        with monkeypatch.context() as patch:
            original = getattr(adapter, op)

            def fail(t, *args):
                failed.append(t)
                if op == "upsert":
                    original(t, *args)
                    raise ConnectionError("lost first batch acknowledgement")
                if op == "index":
                    adapter.inspect(t)
                    pytest.fail("accepted missing index")
                raise TimeoutError("flush unavailable")

            patch.setattr(adapter, op, fail)
            with pytest.raises({"upsert": ConnectionError, "index": InvalidDense, "flush": TimeoutError}[op]):
                await run(op, 1)
        result = await state(op)
        assert result.run_state == "failed" and result.winner_id is None
        assert not result.publish_eligible and result.completed_mask == 7
        assert result.display_version_id == ctx.scope.display
        assert (await run("old")).receipt == old.receipt

    partial = failed[0]
    adapter.flush(partial)
    adapter.index(partial)
    with pytest.raises(InvalidDense):
        verify(partial, adapter.rows(partial))

    with monkeypatch.context() as patch:
        write = adapter.upsert
        stale = []

        def once(t, *args):
            write(t, *args)
            if not stale:
                stale.append(t)
                raise ConnectionError("interrupted")

        patch.setattr(adapter, "upsert", once)
        recovered = await run("retry")
    t = recovered.target
    assert stale[0].scope != t.scope and recovered.coverage.ok
    assert (await run("retry")).receipt == recovered.receipt

    async def guard(current):
        if current.claim.attempt != (await state("retry")).winner_id:
            raise Lost

    with pytest.raises(Lost):
        await construct(adapter, stale[0], guard)
    adapter.upsert(stale[0], 0, 1)
    assert (await run("retry")).receipt == recovered.receipt

    name = t.collection
    with closing(adapter.rows(t)) as stream:
        first = next(stream)
    key = first["pk"]
    adapter.upsert(t, key-1, key)
    assert verify(t, adapter.rows(t)) == recovered.coverage
    print("repeat upsert verified", recovered.coverage.actual)
    client.delete(name, ids=[key])
    with pytest.raises(CoverageError):
        await run("retry")
    assert (await state("retry")).run_state == "succeeded"
    adapter.upsert(t, key-1, key)
    extra = t.payload.count + 1
    client.insert(name, [dict(first, pk=extra)])
    with pytest.raises(CoverageError):
        await run("retry")
    client.delete(name, ids=[extra])
    bad = list(first["vector"])
    bad[0] = 2.
    for changes in (dict(vector=bad), dict(scope=old.target.scope)):
        client.upsert(name, [dict(first, **changes)])
        with pytest.raises(CoverageError):
            await run("retry")
    adapter.upsert(t, key-1, key)
    assert (await run("retry")).receipt == recovered.receipt
    with pytest.raises(InvalidDense):
        await seal(adapter, replace(recovered, receipt=bytes(32)))
    with pytest.raises(SealBlocked):
        await seal(adapter, recovered)
    # A blocked seal confers no protection. Demonstrate a still-live storage writer.
    client.upsert(name, [dict(first, vector=bad)])
    with pytest.raises(CoverageError):
        await seal(adapter, recovered)
    adapter.upsert(t, key-1, key)
    assert (await run("retry")).receipt == recovered.receipt
    print("seal blocked, independent write visible, restored")
    ack = client.insert(name, [first])
    total = client.query(name, filter="", output_fields=["count(*)"],
                         consistency_level="Strong")[0]["count(*)"]
    print("repeat insert", ack["insert_count"], "count", total, "expected", t.payload.count)
    assert ack["insert_count"] == 1
    with pytest.raises(InvalidDense):
        verify(t, adapter.rows(t))
    client.delete(name, ids=[key])
    adapter.upsert(t, key-1, key)
    assert (await run("retry")).receipt == recovered.receipt
    assert (await run("old")).receipt == old.receipt

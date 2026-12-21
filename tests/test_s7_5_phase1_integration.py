"""Real isolated PG17 + Milvus 3.0.3 checks for S7.5 Phase 1.

Run only through the private Unix relay to cdp-s75-6c31 and the transactional
PG17 test database. Every Milvus database created here has a unique test name
and is removed in the same test.
"""
import asyncio
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from struct import Struct
from threading import Thread
from uuid import UUID, uuid4
import os

import pytest
from pymilvus import MilvusClient
from sqlalchemy import text

from app.api.authentication import COOKIE
from app.repositories.knowledge import allow
from app.services.authentication import resolve_context
from app.services.chunk_builds import ChunkBuildService
from app.services.dense_build import DenseBuild
from app.services.dense_contract import InvalidDense
from app.services.dense_milvus import MilvusDense
from app.services.dense_query import AuthorizedDenseQuery
from app.services.dense_verify import verify
from app.services.embedding_contract import Space
from app.services.embedding_foundation import MockEmbeddings
from app.services.milvus_filter import DenseFilter
from app.services.parse_bundle import Bundles
from app.services.private_assets import Assets
from tests.test_s7_3_final_integration import (
    RECURSIVE, TOKEN_WINDOW, TextOnlyVision, markdown_bundle, sample,
)
from tests.test_s7_5_recovery import SOCKET, _bridge
from tests.test_v5_assets import pdf, store, upload, accepted
from tests.test_v5_knowledge import actor, attach, document, library
from tests.test_v5_processing import grant, queue, sql


async def _forward(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def relay_main():
    async def bridge(reader, writer):
        other, sink = await asyncio.open_connection(
            os.getenv("S75_MILVUS_REMOTE", "vector"), 19530)
        await asyncio.gather(_forward(reader, sink), _forward(other, writer),
                             return_exceptions=True)

    async with await asyncio.start_unix_server(bridge, SOCKET) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(relay_main())


@pytest.fixture
def milvus_uri():
    if os.getenv("S75_PHASE1") != "1":
        pytest.skip("requires the private S7.5 Phase 1 relay")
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


async def finish_markdown(ctx, doc_id, label):
    ctx.mock.raw = markdown_bundle(label)
    ctx.http._transport.app.state.version_vision = TextOnlyVision()
    path = f"{ctx.kb}/documents/{doc_id}/runs"
    for step, target in (("parse", 1), ("markdown", 2)):
        processing_id = await queue(ctx, f"{label}-{step}", path=path, target=target)
        async with ctx.factory.begin() as db:
            claim = await ctx.worker._take(db, processing_id)
        assert claim is not None and claim.run == processing_id
        assert await ctx.worker._execute(claim)
    version = await sql(ctx, """SELECT v.version_id,v.markdown_id FROM v5_versions v
        JOIN kb_documents d ON d.display_version_id=v.version_id
        WHERE d.kb_document_id=:doc AND v.run_id=:run AND v.state='published'""",
        doc=doc_id, run=processing_id)
    assert version.markdown_id is not None
    return version.version_id, version.markdown_id


async def add_document(ctx, label):
    asset = accepted(await upload(ctx.http, pdf(), key=f"{label}-asset", name=f"{label}.pdf"))
    doc_id = UUID(document(await attach(ctx.http, ctx.kb, asset, key=f"{label}-attach",
                                        confidential=False)))
    await grant(ctx, doc=str(doc_id))
    _, markdown_id = await finish_markdown(ctx, doc_id, label)
    return doc_id, markdown_id


async def build_document(ctx, doc_id, markdown_id, label, strategy, params=None, *, force=False):
    async with ctx.factory() as db:
        token = ctx.http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        assert principal is not None
        return await ChunkBuildService(Assets(db, principal, token, ctx.store)).build(
            kb_id=UUID(ctx.kb.split("/")[-1]), doc_id=doc_id, markdown_id=markdown_id,
            strategy_id=strategy, request_key=f"{ctx.test_run_id}-{label}", service_id=ctx.binding.service,
            params=params, force=force,
        )


async def embed_document(ctx, doc_id, build_id, label, space=None):
    kb = UUID(ctx.kb.split("/")[-1])
    revision = await sql(ctx, "SELECT binding_rev,config_rev FROM v5_knowledge_bases WHERE kb_id=:k", k=kb)
    async with ctx.factory() as db:
        token = ctx.http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        assert principal is not None
        return await MockEmbeddings(Assets(db, principal, token, ctx.store)).execute(
            kb_id=kb, doc_id=doc_id, build_id=build_id, service_id=ctx.binding.service,
            request_key=f"{ctx.test_run_id}-{label}",
            space=space or Space(9, revision.binding_rev, 2), config_rev=revision.config_rev,
        )


async def build_dense(ctx, doc_id, embedding_id, label, adapter):
    return await DenseBuild(ctx.factory, Bundles(ctx.store), adapter).execute(
        kb_id=UUID(ctx.kb.split("/")[-1]), doc_id=doc_id, embedding_id=embedding_id,
        actor_id=UUID(ctx.uid), service_id=ctx.binding.service,
        request_key=f"{ctx.test_run_id}-dense-{label}", attempts=2,
    )


async def service_for(http, factory, store, adapter):
    async with factory() as db:
        token = http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        assert principal is not None
        return db, AuthorizedDenseQuery(Assets(db, principal, token, store), adapter)


async def query_as(http, factory, store, adapter, selection):
    db, service = await service_for(http, factory, store, adapter)
    try:
        return await service.query(selection)
    finally:
        await db.close()


async def search_as(http, factory, store, adapter, selection, vector, top_k=3):
    db, service = await service_for(http, factory, store, adapter)
    try:
        return await service.search(selection, vector, top_k=top_k)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_multi_build_multi_embedding_metadata_filters_and_authorization(
        milvus_uri, sample, store, monkeypatch):
    token_path = Path(os.getenv("S75_MILVUS_ROOT_SECRET", "/admin/secret"))
    token = "root:" + token_path.read_text(encoding="utf-8").strip()
    database = "cdp_v5_test_" + uuid4().hex
    admin = MilvusClient(uri=milvus_uri, token=token, dedicated=True, timeout=30)
    admin.create_database(database)
    owned = {}
    adapter = MilvusDense(milvus_uri, database, token=token, batch_size=4)
    original_ensure = adapter.ensure

    def tracked(target):
        owned[target.collection] = target.scope
        return original_ensure(target)

    monkeypatch.setattr(adapter, "ensure", tracked)
    try:
        kb_a = UUID(sample.kb.split("/")[-1])
        doc_a = UUID(sample.doc)
        markdown_a = sample.markdown_id
        doc_b, markdown_b = await add_document(sample, sample.test_run_id + "-B")
        kb_b_url = await library(sample.http, slug="phase1-b-" + uuid4().hex[:12])
        other = SimpleNamespace(**vars(sample))
        other.kb = kb_b_url
        other.test_run_id = uuid4().hex
        doc_c, markdown_c = await add_document(other, other.test_run_id + "-C")
        kb_c = UUID(other.kb.split("/")[-1])

        native = await build_document(sample, doc_a, markdown_a, "native", "cdp_native")
        recursive = await build_document(sample, doc_a, markdown_a, "recursive", "recursive", RECURSIVE)
        recursive_replay = await build_document(
            sample, doc_a, markdown_a, "recursive-replay", "recursive", RECURSIVE)
        recursive_force = await build_document(
            sample, doc_a, markdown_a, "recursive-force", "recursive", RECURSIVE, force=True)
        token_window = await build_document(
            sample, doc_a, markdown_a, "token-window", "token_window", TOKEN_WINDOW)
        assert recursive_replay.build_id == recursive.build_id
        assert len({native.build_id, recursive.build_id, recursive_force.build_id,
                    token_window.build_id}) == 4
        assert min(native.chunk_count, recursive.chunk_count, token_window.chunk_count) > 0

        build_b = await build_document(sample, doc_b, markdown_b, "B-build", "recursive", RECURSIVE)
        build_c = await build_document(other, doc_c, markdown_c, "C-build", "cdp_native")

        revision_a = await sql(sample, "SELECT binding_rev FROM v5_knowledge_bases WHERE kb_id=:k", k=kb_a)
        revision_c = await sql(other, "SELECT binding_rev FROM v5_knowledge_bases WHERE kb_id=:k", k=kb_c)
        e_native = await embed_document(
            sample, doc_a, native.build_id, "e-native", Space(9, revision_a.binding_rev, 2))
        e_rec_cos = await embed_document(
            sample, doc_a, recursive.build_id, "e-rec-cos", Space(9, revision_a.binding_rev, 2))
        e_rec_l2 = await embed_document(
            sample, doc_a, recursive.build_id, "e-rec-l2", Space(9, revision_a.binding_rev, 3, "l2"))
        e_rec_13 = await embed_document(
            sample, doc_a, recursive.build_id, "e-rec-13", Space(13, revision_a.binding_rev, 2))
        e_force = await embed_document(
            sample, doc_a, recursive_force.build_id, "e-force", Space(10, revision_a.binding_rev, 2))
        e_token = await embed_document(
            sample, doc_a, token_window.build_id, "e-token", Space(11, revision_a.binding_rev, 2))
        e_b = await embed_document(
            sample, doc_b, build_b.build_id, "e-B", Space(7, revision_a.binding_rev, 2))
        e_c = await embed_document(
            other, doc_c, build_c.build_id, "e-C", Space(12, revision_c.binding_rev, 2))
        assert len({e_rec_cos, e_rec_l2, e_rec_13}) == 3

        dense = {
            "native": await build_dense(sample, doc_a, e_native, "native", adapter),
            "rec_cos": await build_dense(sample, doc_a, e_rec_cos, "rec-cos", adapter),
            "rec_l2": await build_dense(sample, doc_a, e_rec_l2, "rec-l2", adapter),
            "rec_13": await build_dense(sample, doc_a, e_rec_13, "rec-13", adapter),
            "force": await build_dense(sample, doc_a, e_force, "force", adapter),
            "token": await build_dense(sample, doc_a, e_token, "token", adapter),
            "B": await build_dense(sample, doc_b, e_b, "B", adapter),
            "C": await build_dense(other, doc_c, e_c, "C", adapter),
        }
        targets = [item.target for item in dense.values()]
        assert len({target.scope for target in targets}) == len(targets) == 8
        assert len({target.collection for target in targets}) == len(targets) == 8
        assert {target.payload.dimension for target in targets} >= {7, 9, 10, 11, 12, 13}
        assert len({dense["rec_cos"].target.scope, dense["rec_l2"].target.scope,
                    dense["rec_13"].target.scope}) == 3
        assert len(owned) == 8
        for target in targets:
            assert target.metadata(0)["pk"] == 1
            assert [target.metadata(seq)["pk"] for seq in range(target.payload.count)] == list(
                range(1, target.payload.count + 1))

        async with sample.factory.begin() as db:
            assert await db.scalar(text("""SELECT
                (SELECT count(*) FROM v5_index_versions WHERE doc_id=:a) +
                (SELECT count(*) FROM v5_index_versions WHERE doc_id=:b) +
                (SELECT count(*) FROM v5_index_versions WHERE doc_id=:c)"""),
                {"a": doc_a, "b": doc_b, "c": doc_c}) == 0
            await allow(db, UUID(sample.uid), UUID(sample.uid), {"search"}, doc_id=doc_a)
            await db.execute(text("""INSERT INTO resource_grants(
                grant_id,grantee_id,doc_id,action,effect) VALUES(
                :id,:grantee,:doc,'search','deny')"""),
                {"id": uuid4(), "grantee": UUID(sample.uid), "doc": doc_b})
            await db.execute(text("""INSERT INTO resource_grants(
                grant_id,grantee_id,kb_id,action,effect) VALUES(
                :id,:grantee,:kb,'view','deny')"""),
                {"id": uuid4(), "grantee": UUID(sample.uid), "kb": kb_c})

        # Count only actual Milvus reads after construction.
        calls = []
        original_rows = adapter.filtered_rows
        original_search = adapter.filtered_search

        def counted_rows(plan):
            calls.append(("query", plan.target.scope))
            return original_rows(plan)

        def counted_search(plan, vector, top_k):
            calls.append(("search", plan.target.scope))
            return original_search(plan, vector, top_k)

        monkeypatch.setattr(adapter, "filtered_rows", counted_rows)
        monkeypatch.setattr(adapter, "filtered_search", counted_search)

        a_targets = [dense[name].target for name in
                     ("native", "rec_cos", "rec_l2", "rec_13", "force", "token")]
        a_rows = sum(target.payload.count for target in a_targets)

        # Level 1: KB only. Doc B is in KB-A but explicitly denied; Doc C is in an unauthorized KB.
        kb_result = await query_as(sample.http, sample.factory, store, adapter, DenseFilter(kb_id=kb_a))
        assert {scope.scope for scope in kb_result.scopes} == {target.scope for target in a_targets}
        assert len(kb_result.rows) == a_rows
        assert all(item.metadata["doc_id"] == str(doc_a) for item in kb_result.rows)
        assert all(item.metadata["doc_id"] != str(doc_b) for item in kb_result.rows)

        # Empty authorization and tampered scopes must not fall back to an unfiltered Milvus call.
        before = len(calls)
        assert not (await query_as(sample.http, sample.factory, store, adapter,
                                   DenseFilter(kb_id=kb_a, doc_id=doc_b))).rows
        assert not (await query_as(sample.http, sample.factory, store, adapter,
                                   DenseFilter(kb_id=kb_c))).rows
        assert not (await query_as(sample.http, sample.factory, store, adapter,
                                   DenseFilter(scope=dense["B"].target.scope))).rows
        async with actor(sample.factory, store) as (outsider, outsider_id, _):
            assert outsider_id != sample.uid
            assert not (await query_as(outsider, sample.factory, store, adapter, DenseFilter())).rows
        assert len(calls) == before

        # Level 2: KB + Document.
        doc_result = await query_as(sample.http, sample.factory, store, adapter,
                                    DenseFilter(kb_id=kb_a, doc_id=doc_a))
        assert len(doc_result.scopes) == 6 and len(doc_result.rows) == a_rows

        # Level 3: Document + ChunkBuild. The forced rebuild is a distinct build.
        build_result = await query_as(sample.http, sample.factory, store, adapter,
                                      DenseFilter(doc_id=doc_a, build_id=recursive.build_id))
        assert {scope.scope for scope in build_result.scopes} == {
            dense["rec_cos"].target.scope, dense["rec_l2"].target.scope,
            dense["rec_13"].target.scope,
        }
        assert len(build_result.rows) == 3 * recursive.chunk_count
        assert all(row.metadata["build_id"] == str(recursive.build_id) for row in build_result.rows)

        # Level 4: ChunkBuild + Embedding. Same-dimension cosine/l2 embeddings never mix.
        embedding_result = await query_as(
            sample.http, sample.factory, store, adapter,
            DenseFilter(build_id=recursive.build_id, embedding_id=e_rec_l2))
        assert len(embedding_result.scopes) == 1
        assert embedding_result.scopes[0].scope == dense["rec_l2"].target.scope
        assert all(row.metadata["embedding_id"] == str(e_rec_l2) for row in embedding_result.rows)

        # Level 5: complete pinned staging scope plus generation.
        full_selection = DenseFilter(
            kb_id=kb_a, doc_id=doc_a, build_id=recursive.build_id,
            embedding_id=e_rec_l2, generation=dense["rec_l2"].target.generation,
            scope=dense["rec_l2"].target.scope,
        )
        full = await query_as(sample.http, sample.factory, store, adapter, full_selection)
        assert len(full.scopes) == 1 and len(full.rows) == recursive.chunk_count
        mapping = full.scopes[0]
        assert (mapping.kb_id, mapping.doc_id, mapping.markdown_id, mapping.build_id,
                mapping.embedding_id, mapping.scope) == (
            kb_a, doc_a, markdown_a, recursive.build_id, e_rec_l2,
            dense["rec_l2"].target.scope)
        expected_by_seq = {seq: dense["rec_l2"].target.metadata(seq)
                           for seq in range(recursive.chunk_count)}
        assert {row.metadata["seq"]: row.metadata for row in full.rows} == expected_by_seq
        async with sample.factory() as db:
            stored_chunks = (await db.execute(text(
                "SELECT chunk_id FROM v5_chunks WHERE build_id=:b"),
                {"b": recursive.build_id})).all()
        assert {row.metadata["chunk_id"] for row in full.rows} == {
            str(row.chunk_id) for row in stored_chunks
        }

        # A row with foreign scope/build metadata in the same collection is excluded by
        # the mandatory server target predicates, then removed without touching other rows.
        target = dense["rec_l2"].target
        rogue_pk = target.payload.count + 1
        rogue = dict(target.metadata(0), pk=rogue_pk, seq=target.payload.count,
                     scope=dense["B"].target.scope, build_id=str(build_b.build_id),
                     chunk_id=str(uuid4()), chunk_sha="b" * 64,
                     vector=list(Struct(f"<{target.payload.dimension}f").unpack(
                         target.payload.vector(0))))
        db_client = MilvusClient(uri=milvus_uri, db_name=database, token=token,
                                 dedicated=True, timeout=30)
        try:
            assert db_client.insert(target.collection, [rogue])["insert_count"] == 1
            assert len((await query_as(sample.http, sample.factory, store, adapter,
                                       full_selection)).rows) == recursive.chunk_count
            vector = list(Struct(f"<{target.payload.dimension}f").unpack(target.payload.vector(0)))
            searched = await search_as(sample.http, sample.factory, store, adapter,
                                       full_selection, vector, top_k=3)
            assert searched.hits and searched.hits[0].pk == 1
            assert all(hit.metadata["scope"] == target.scope for hit in searched.hits)
            with pytest.raises(InvalidDense):
                await search_as(sample.http, sample.factory, store, adapter,
                                full_selection, [0.0] * (target.payload.dimension - 1))
            db_client.delete(target.collection, ids=[rogue_pk])
        finally:
            db_client.close()
        assert verify(target, adapter.rows(target)).ok

        # Client-selected scope cannot override a missing grant.
        before = len(calls)
        assert not (await search_as(sample.http, sample.factory, store, adapter,
                                    DenseFilter(scope=dense["B"].target.scope),
                                    [0.0] * dense["B"].target.payload.dimension)).hits
        assert len(calls) == before
        assert build_b.build_id != recursive.build_id and markdown_b != markdown_a
    finally:
        adapter.close()
        with closing(MilvusClient(uri=milvus_uri, db_name=database, token=token,
                                  dedicated=True, timeout=30)) as client:
            names = client.list_collections(timeout=10)
            assert all(name in owned for name in names)
            for name in names:
                client.drop_collection(name)
        admin.drop_database(database)
        assert database not in admin.list_databases()
        admin.close()

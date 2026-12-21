"""S7.3-B directed tests. Integration uses only the S7.2 validation target."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

from pydantic import SecretStr
import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import chunk_builds as api
from app.api.authentication import COOKIE, get_db_session
from app.db import bootstrap_runtime, bootstrap_v5
from app.db.bootstrap_store import Candidate
from app.repositories import versions
from app.repositories.assets import Conflict, Hidden
from app.repositories.chunk_builds import ChunkBuildRepository, SourceScope
from app.services.asset_storage import Unavailable
from app.services.authentication import resolve_context
from app.services.chunk_build_validation import BuildIdentity, InvalidBuild, output_manifest
from app.services.chunk_builds import ChunkBuildService, MarkdownVersionAdapter, REGISTRY
from app.services.chunking.contracts import sha256_bytes
from app.services.chunking.markdown_input import MarkdownInput
from app.services.chunking.tokenizer import QWEN3_EMBEDDING_0_6B
from app.services.private_assets import Assets
from tests.test_v5_assets import integration, store
from tests.test_v5_chunk_foundation import DATABASE, REVISION
from tests.test_v5_knowledge import actor
from tests.test_v5_versions import make, scenario


def test_t1_markdown_adapter(monkeypatch):
    doc, md, vid, owner = (uuid4() for _ in range(4))
    raw = "# 文件\r\nMarkdown 内容\n"
    proof = SimpleNamespace(sha=sha256_bytes(raw))
    node = SimpleNamespace(data=raw.encode(), obj=proof, spec={})

    async def select_version(self, scope, markdown_id):
        return SimpleNamespace(version_id=vid) if (scope.doc, markdown_id) == (doc, md) else None

    async def version(db, doc_id, version_id):
        assert (doc_id, version_id) == (doc, vid)
        return SimpleNamespace(markdown_id=md, actor_id=owner, version_id=vid, state="published")

    async def load(db, bundles, doc_id, principal, markdown_id, kind, *, version_id):
        assert (doc_id, principal, markdown_id, kind, version_id) == (doc, owner, md, "markdown", vid)
        return node

    monkeypatch.setattr(ChunkBuildRepository, "version_for_markdown", select_version)
    monkeypatch.setattr(versions, "version", version)
    monkeypatch.setattr(versions, "load", load)

    async def run():
        adapter = MarkdownVersionAdapter(SimpleNamespace(db=None, owner=owner, policy=None), uuid4())
        scope = SourceScope(doc, vid, False, False)
        result = await adapter.load_authorized(scope, md, None)
        assert result == MarkdownInput(doc, md, raw, proof.sha)
        with pytest.raises(FrozenInstanceError):
            result.markdown = "changed"
        with pytest.raises(Hidden):
            await adapter.load_authorized(SourceScope(uuid4(), vid, False, False), md, None)
        proof.sha = bytes(32)
        with pytest.raises(Unavailable):
            await adapter.load_authorized(scope, md, None)

    asyncio.run(run())


@pytest.mark.parametrize(("strategy_id", "raw"), [
    ("cdp_native", "# Intro\r\n\r\nText with   spaces.\r\n\r\n```py\r\nx = 1\r\n```\r\n"),
    ("recursive", "# Intro\r\rText with   spaces.\r\r```py\rx = 1\r```\r"),
])
def test_t2_t6_strategy_manifest(strategy_id, raw):
    source = MarkdownInput(uuid4(), uuid4(), raw, sha256_bytes(raw))
    strategy = REGISTRY.get(strategy_id)
    identity = BuildIdentity(
        source, strategy_id, strategy.strategy_rev, strategy.normalize_config(), strategy.implementation_rev
    )
    chunks = REGISTRY.chunk(strategy_id, raw)
    manifest = json.loads(output_manifest(identity, chunks))
    assert manifest["count"] == len(chunks) > 0
    assert output_manifest(identity, chunks) == output_manifest(identity, REGISTRY.chunk(strategy_id, raw))
    chunks[0].metadata["heading_path"] = {"bad": "heading"}
    with pytest.raises(InvalidBuild):
        output_manifest(identity, chunks)


@asynccontextmanager
async def migrator_factory():
    path = os.getenv("CDP_S72_TEST_CREDENTIALS")
    if not path:
        pytest.skip("Requires the S7.2 isolation credentials")
    candidate = Candidate(host="127.0.0.1", port=25434, database=DATABASE, username=bootstrap_v5.V5_MIGRATOR,
                          password=SecretStr(json.loads(Path(path).read_text(encoding="utf8"))["migrator"]),
                          ssl_mode="disable")
    engine = bootstrap_runtime._temporary(candidate, command_timeout=12)

    @event.listens_for(engine.sync_engine, "connect")
    def guard(conn, _):
        async def verified(raw):
            identity = await raw.fetchrow("""SELECT current_database(),current_user,session_user,
                current_setting('server_version_num')::int/10000,
                (SELECT version_num FROM alembic_version),
                EXISTS(SELECT FROM pg_database WHERE datname='cdp_v5_dev')""")
            assert tuple(identity) == (DATABASE, bootstrap_v5.V5_MIGRATOR, bootstrap_v5.V5_MIGRATOR,
                                       17, REVISION, False)

        conn.run_async(verified)

    try:
        yield async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    finally:
        await engine.dispose()


async def invoke(context, operator, markdown_id, key, *, strategy_id="recursive", params=None, force=False):
    async with operator() as db:
        token = context.http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        assert principal and principal.principal_id == UUID(context.uid)
        assets = Assets(db, principal, token, context.store)
        return await ChunkBuildService(assets).build(kb_id=UUID(context.kb.split("/")[-1]), doc_id=UUID(context.doc),
            markdown_id=markdown_id, strategy_id=strategy_id, request_key=key, service_id=context.binding.service,
            params=params, force=force)


@integration
async def test_t1_through_t8_postgresql_builds_and_read_acl(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch, count=0) as c, migrator_factory() as operator:
        md, _ = await make(c)
        markdown_id = md.markdown_id
        native = await invoke(c, operator, markdown_id, "native", strategy_id="cdp_native")
        params = {"chunk_size": 3, "overlap": 1}
        first = await invoke(c, operator, markdown_id, "recursive", params=params)
        assert native.chunk_count > 0 and first.chunk_count > 2
        assert native.validation == first.validation == "passed_at_build"
        assert (await invoke(c, operator, markdown_id, "recursive", params=params)).build_id == first.build_id
        assert (await invoke(c, operator, markdown_id, "reuse", params=params)).build_id == first.build_id
        assert (await invoke(c, operator, markdown_id, "reuse", params=params)).build_id == first.build_id
        with pytest.raises(Conflict):
            await invoke(c, operator, markdown_id, "reuse", params={"chunk_size": 4})
        with pytest.raises(Hidden):
            await invoke(c, operator, uuid4(), "unknown-source")
        token = QWEN3_EMBEDDING_0_6B
        token_build = await invoke(
            c, operator, markdown_id, "token", strategy_id="token_window",
            params={
                "tokenizer_id": token.tokenizer_id,
                "tokenizer_revision": token.tokenizer_rev,
                "token_size": 8,
                "token_overlap": 2,
            },
        )
        assert token_build.chunk_count > 0
        forced = await invoke(c, operator, markdown_id, "force", params=params, force=True)
        assert forced.build_id != first.build_id and forced.params_hash == first.params_hash
        assert (await invoke(c, operator, markdown_id, "force", params=params, force=True)).build_id == forced.build_id
        async with operator() as db:
            repo = ChunkBuildRepository(db)
            left, _ = await repo.page(first.doc_id, first.build_id)
            right, _ = await repo.page(forced.doc_id, forced.build_id)
            assert [row.sha for row in left] == [row.sha for row in right]
            assert not {row.chunk_id for row in left} & {row.chunk_id for row in right}
            assert await repo.count(first.doc_id, first.build_id) == len(left) == first.chunk_count
            assert await repo.count(uuid4(), first.build_id) == 0
            assert await repo.page(uuid4(), first.build_id) == ([], False)

        app = c.http._transport.app
        app.include_router(api.router, prefix="/api/v1")
        url = c.url.removesuffix("/versions") + "/chunk-builds"
        strategies = await c.http.get("/api/v1/chunking/strategies")
        assert strategies.status_code == 200
        by_id = {view["strategy_id"]: view for view in strategies.json()}
        assert by_id["cdp_native"]["available"] and by_id["recursive"]["available"]
        assert by_id["token_window"]["available"]
        assert by_id["token_window"]["unavailable_reason"] is None
        assert (await c.http.get(url)).status_code == 503  # The actual App role's 0024 ACL is still closed.
        assert (await c.http.post(url, json={})).status_code == 405

        async def read_validation_only():
            async with operator() as db:
                yield db

        app.dependency_overrides[get_db_session] = read_validation_only
        response = await c.http.get(url)
        assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
        assert [row["build_id"] for row in response.json()] == [str(x.build_id) for x in (forced, first, native)]
        detail_url = f"{url}/{first.build_id}"
        detail = (await c.http.get(detail_url)).json()
        assert detail["params"] == params and detail["display_name"] == "Recursive Text Splitter"
        assert detail["strategy_rev"] and detail["created_at"] and detail["status"] == "succeeded"
        seqs, cursor = [], None
        while len(seqs) < first.chunk_count:
            query = {"page_size": 2, **({"cursor": cursor} if cursor else {})}
            page = await c.http.get(detail_url + "/chunks", params=query)
            assert page.status_code == 200
            result = page.json()
            assert result["build_id"] == str(first.build_id) and result["total"] == len(left)
            seqs.extend(chunk["seq"] for chunk in result["items"])
            cursor = result["next_cursor"]
            if cursor:
                foreign = await c.http.get(f"{url}/{forced.build_id}/chunks", params={"cursor": cursor})
                assert foreign.status_code == 400
            else:
                break
        assert seqs == list(range(first.chunk_count)) and cursor is None
        assert (await c.http.get(detail_url + "/chunks", params={"page_size": 101})).status_code == 422
        async with actor(factory, store) as (other, _, _):
            other._transport.app.include_router(api.router, prefix="/api/v1")
            for path in (url, detail_url, detail_url + "/chunks"):
                assert (await other.get(path)).status_code == 404


@integration
async def test_t9_dual_session_race_rollback_and_incomplete_reuse(factory, store, monkeypatch):
    async with scenario(factory, store, monkeypatch, count=0) as c, migrator_factory() as operator:
        md, _ = await make(c)
        params = {"chunk_size": 3}
        left, right = await asyncio.gather(*(
            invoke(c, operator, md.markdown_id, "concurrent", params=params, force=True) for _ in range(2)))
        assert left.build_id == right.build_id
        race = await asyncio.gather(
            invoke(c, operator, md.markdown_id, "different", params={"chunk_size": 5}),
            invoke(c, operator, md.markdown_id, "different", params={"chunk_size": 6}), return_exceptions=True)
        assert sum(isinstance(result, Conflict) for result in race) == 1
        assert sum(hasattr(result, "build_id") for result in race) == 1

        persist = ChunkBuildRepository.persist

        async def broken(repo, build_id, *args):
            await persist(repo, build_id, *args)
            await repo.db.execute(text("DELETE FROM v5_chunks WHERE build_id=:build AND seq=0"), {"build": build_id})

        with monkeypatch.context() as faults:
            faults.setattr(ChunkBuildRepository, "persist", broken)
            with pytest.raises(InvalidBuild):
                await invoke(c, operator, md.markdown_id, "rollback", params=params, force=True)
        async with operator.begin() as db:
            repo = ChunkBuildRepository(db)
            assert await repo.receipt(left.doc_id, UUID(c.uid), "rollback") is None
            assert await repo.count(left.doc_id, left.build_id) == left.chunk_count
            await db.execute(text("DELETE FROM v5_chunks WHERE build_id=:build AND seq=0"), {"build": left.build_id})
        with pytest.raises(InvalidBuild):
            await invoke(c, operator, md.markdown_id, "concurrent", params=params, force=True)
        fixed = await invoke(c, operator, md.markdown_id, "rollback", params=params)
        assert fixed.build_id != left.build_id and fixed.chunk_count == left.chunk_count

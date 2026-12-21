"""Workstream B against the approved PG17 database, using its migrator role."""

from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
from uuid import UUID, uuid4
from zipfile import ZipFile

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api import chunk_builds as api
from app.api.authentication import COOKIE
from app.api.private_assets import storage
from app.models.identity import Principal
from app.repositories.assets import Conflict, Hidden
from app.repositories.chunk_builds import ChunkBuildRepository, SourceScope
from app.schemas.chunk_builds import BuildView, ChunkPage
from app.services.authentication import resolve_context
from app.services.chunk_build_validation import (
    BuildIdentity, BuildValidator, InvalidBuild, output_manifest,
)
from app.services.chunk_builds import ChunkBuildService, MarkdownVersionAdapter, REGISTRY
from app.services.chunking.build_identity import build_request_signature
from app.services.chunking.configuration import defaults
from app.services.chunking.contracts import (
    COMPACT_REV, COMPACT_STRATEGY_REV, METADATA_SCHEMA_REV, StrategyUnavailableError, sha256_bytes,
)
from app.services.chunking.markdown_input import MarkdownInput
from app.services.chunking.tokenizer import QWEN3_EMBEDDING_0_6B
from app.services.chunking.token_window import TokenWindowStrategy
from app.services.chunking import token_window as token_window_module
from app.services.parse_bundle import Bundles, fingerprints
from app.services.private_assets import Assets
from app.services.structure_bundle import quality_build
from tests.test_s7_3_builds import invoke
from tests.test_v5_assets import store
from tests.test_v5_identity import client
from tests.test_v5_knowledge import actor
from tests.test_v5_processing import example, queue, sql


# Keep the small document multi-page and multi-shard for paging and embedding retries.
SMALL_NATIVE = dict(min_tokens=0, target_tokens=48, max_tokens=64, overlap_tokens=4)
RECURSIVE = {"chunk_size": 12, "overlap": 2}
TOKEN_WINDOW = {
    "tokenizer_id": QWEN3_EMBEDDING_0_6B.tokenizer_id,
    "tokenizer_revision": QWEN3_EMBEDDING_0_6B.tokenizer_rev,
    "token_size": 8,
    "token_overlap": 2,
}


class TextOnlyVision:
    """Supply vision settings for the Markdown fixture and forbid inference."""

    async def resolve(self, db, options):
        return {"fixture": "text-only"}, None, None

    async def current(self, db, doc, user, service, settings, *, outbound):
        assert settings == {"fixture": "text-only"} and not outbound
        return None, None


def markdown_bundle(run_id, *, paragraphs=1):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(
            "p/raw.md",
            f"# Integration {run_id}\n\nAlpha beta gamma delta.\n\n"
            "## Details\n\n" + "One two three four five six.\n\n" * paragraphs,
        )
        archive.writestr("p/raw_middle.json", '{"pdf_info":[]}')
        archive.writestr("p/raw_content_list.json", "[]")
    return data.getvalue()


def _test_database():
    url = make_url(os.environ["DATABASE_URL"])
    assert (url.drivername, url.host, url.port, url.database, url.username, url.password, url.query) == (
        "postgresql+asyncpg", "127.0.0.1", 5432, "cdp_v5_s6_check", "cdp_v5_migrator", None, {},
    )
    return url


@asynccontextmanager
async def manager(factory, store):
    from app.api import private_assets
    from app.services.user_admin import initialize_super_admin
    from tests.test_v5_user_admin import create_account, employee_id, password
    from tests.test_phase2_knowledge_permissions import kb_signed_in

    # All work is inside the test's outer rollback. Never reset a preexisting SA.
    async with factory() as db:
        admin = await initialize_super_admin(db, employee_id("super"), "Test SA", password())
    owner, secret = await create_account(factory, admin, "owner", role="ADMIN")
    async with kb_signed_in(factory, store, owner.employee_id, secret) as http:
        http._transport.app.include_router(private_assets.router, prefix="/api/v1")
        yield http, str(owner.user_id), owner.employee_id


@pytest_asyncio.fixture
async def sample(store):
    url = _test_database()
    run_id = uuid4().hex
    engine = create_async_engine(url, poolclass=NullPool, connect_args={"timeout": 5, "command_timeout": 12})
    doc_id = None
    participants = []
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                identity = (await connection.execute(text("""
                    SELECT current_database(), session_user, current_user,
                           current_setting('transaction_read_only')
                """))).one()
                assert tuple(identity) == ("cdp_v5_s6_check", "cdp_v5_migrator", "cdp_v5_migrator", "off")
                # Let app sessions complete their transactions via savepoints, then
                # remove every fixture row and audit event by rolling back this test.
                factory = async_sessionmaker(
                    connection, expire_on_commit=False, autoflush=False, join_transaction_mode="create_savepoint",
                )
                async with example(factory, store, confidential=False, actor_session=manager) as context:
                    doc_id = UUID(context.doc)
                    participants.extend((UUID(context.uid), context.binding.service))
                    context.participants = participants
                    context.test_run_id = run_id
                    context.mock.raw = markdown_bundle(run_id, paragraphs=16)
                    context.worker.vision = TextOnlyVision()
                    app = context.http._transport.app
                    app.state.version_vision = context.worker.vision
                    app.include_router(api.router, prefix="/api/v1")
                    for step, target in (("parse", 1), ("markdown", 2)):
                        processing_id = await queue(context, f"{run_id}-{step}", target=target)
                        # Claim only the known fixture run. Do not poll shared work.
                        async with factory.begin() as db:
                            claim = await context.worker._take(db, processing_id)
                        assert claim is not None and claim.run == processing_id
                        assert await context.worker._execute(claim)
                    version = await sql(context, """
                        SELECT v.version_id, v.markdown_id FROM v5_versions v
                        JOIN kb_documents d ON d.display_version_id=v.version_id
                        WHERE d.kb_document_id=:doc AND v.run_id=:run AND v.state='published'
                    """, doc=doc_id, run=processing_id)
                    assert version.markdown_id is not None
                    context.scope = SourceScope(doc_id, version.version_id, False, False)
                    context.markdown_id = version.markdown_id
                    context.builds_url = f"{context.kb}/documents/{context.doc}/chunk-builds"
                    yield context
                    await connection.execute(text("SET CONSTRAINTS ALL IMMEDIATE"))
            finally:
                await transaction.rollback()
        if doc_id is not None:
            async with engine.connect() as connection:
                remaining = (await connection.execute(text("""
                    SELECT EXISTS (SELECT FROM v5_runs WHERE doc_id=:doc OR request_key LIKE :prefix),
                           EXISTS (SELECT FROM v5_chunk_builds WHERE doc_id=:doc),
                           EXISTS (SELECT FROM kb_documents WHERE kb_document_id=:doc),
                           EXISTS (SELECT FROM principals WHERE principal_id=ANY(CAST(:participants AS uuid[])))
                """), {"doc": doc_id, "prefix": run_id + "-%", "participants": participants})).one()
                assert not any(remaining), f"S7.3 fixture rows remain for {run_id}"
    finally:
        await engine.dispose()


async def build(sample, label, *, strategy="cdp_native", params=None, force=False):
    return await invoke(
        sample, sample.factory, sample.markdown_id, f"{sample.test_run_id}-{label}",
        strategy_id=strategy, params=params, force=force,
    )


async def historical_build(sample, source, label, strategy_id, params):
    """Seed an already produced legacy artifact, without changing the admission policy."""
    assert strategy_id in {"recursive", "token_window"}
    strategy = REGISTRY.get(strategy_id)
    normalized = strategy.normalize_config(params)
    identity = BuildIdentity(source, strategy_id, strategy.strategy_rev, normalized, strategy.implementation_rev)
    chunks = strategy.chunk(source.markdown, normalized)
    manifest = output_manifest(identity, chunks)
    signature = build_request_signature(
        source.doc_id, source.markdown_id, strategy_id, strategy.strategy_rev, normalized, False
    )
    async with sample.factory() as db:
        token = sample.http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        assert principal and principal.principal_id == UUID(sample.uid)
        assets = Assets(db, principal, token, sample.store)
        service = ChunkBuildService(assets)
        async with assets.transaction(sample.binding.service):
            doc, scope = await service.scope(UUID(sample.kb.split("/")[-1]), source.doc_id, "process")
            actor = await db.get(Principal, sample.binding.service)
            assert actor.kind == "service" and actor.status == "active"
            validator = BuildValidator(service.repository, Bundles(sample.store))
            # An implementation change must miss even with the same parameters and strategy revision.
            assert await service._compatible(scope, identity, validator) is None
            claim = await service._record(doc, actor, sample.test_run_id + "-" + label, signature, identity, False)
            result = await service._persist(claim, scope, identity, chunks, manifest, validator)
            match = await service._compatible(scope, identity, validator)
            assert match.build_id == result.build_id
            await validator.validate_snapshot(match, source)
            return result


async def get_source(sample):
    async with sample.factory() as db:
        token = sample.http.cookies[COOKIE]
        async with db.begin():
            principal = await resolve_context(db, token)
        assert principal is not None
        adapter = MarkdownVersionAdapter(Assets(db, principal, token, sample.store), UUID(sample.kb.split("/")[-1]))
        source = await adapter.load_markdown(doc_id=sample.scope.doc, markdown_id=sample.markdown_id)
        assert sample.test_run_id in source.markdown
        return source


@pytest.mark.parametrize(
    ("strategy_id", "params"),
    [
        ("cdp_native", None),
        ("recursive", RECURSIVE),
        ("token_window", TOKEN_WINDOW),
    ],
    ids=["native", "recursive", "token-window"],
)
def test_strategy_implementation_revision(strategy_id, params):
    markdown = "# Versions\n\nAlpha beta gamma.\n"
    source = MarkdownInput(uuid4(), uuid4(), markdown, sha256_bytes(markdown))
    strategy = REGISTRY.get(strategy_id)
    normalized = strategy.normalize_config(params)
    identity = BuildIdentity(
        source, strategy_id, strategy.strategy_rev, normalized, strategy.implementation_rev
    )
    chunks = REGISTRY.chunk(strategy_id, markdown, normalized)
    assert REGISTRY.info(strategy_id).implementation_rev == strategy.implementation_rev
    assert identity.spec["implementation"] == strategy.implementation_rev
    assert all(chunk.metadata["implementation_rev"] == strategy.implementation_rev for chunk in chunks)
    assert output_manifest(identity, chunks)

    wrong = BuildIdentity(
        source, strategy_id, strategy.strategy_rev, normalized,
        strategy.implementation_rev + ".wrong",
    )
    with pytest.raises(InvalidBuild):
        output_manifest(wrong, chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strategy", "params"),
    [
        ("cdp_native", None),
        ("recursive", RECURSIVE),
        ("token_window", TOKEN_WINDOW),
    ],
    ids=["native", "recursive", "token-window"],
)
async def test_strategy_e2e(sample, strategy, params):
    source = await get_source(sample)
    if strategy == "cdp_native":
        result = await build(sample, strategy, strategy=strategy, params=params)
        assert result.strategy_rev == COMPACT_STRATEGY_REV
    else:
        with pytest.raises(StrategyUnavailableError, match="^CHUNK_STRATEGY_DISABLED$"):
            await build(sample, strategy, strategy=strategy, params=params)
        async with sample.factory.begin() as db:
            key = f"{sample.test_run_id}-{strategy}"
            assert await ChunkBuildRepository(db).receipt(source.doc_id, UUID(sample.uid), key) is None
        result = await historical_build(sample, source, "history-" + strategy, strategy, params)
        assert result.strategy_rev == REGISTRY.get(strategy).strategy_rev
        detail = await sample.http.get(f"{sample.builds_url}/{result.build_id}")
        assert detail.status_code == 200 and BuildView.model_validate(detail.json()) == result
    assert (result.doc_id, result.markdown_id, result.strategy_id) == (source.doc_id, source.markdown_id, strategy)
    assert result.status == "succeeded" and result.validation == "passed_at_build"
    response = await sample.http.get(f"{sample.builds_url}/{result.build_id}/chunks")
    assert response.status_code == 200
    page = ChunkPage.model_validate(response.json())
    assert page.build_id == result.build_id and page.next_cursor is None
    assert len(page.items) == page.total == result.chunk_count > 0
    for seq, chunk in enumerate(page.items):
        assert chunk.seq == seq and chunk.sha == sha256_bytes(chunk.text).hex()
        assert chunk.metadata_rev == METADATA_SCHEMA_REV and chunk.metadata["strategy_id"] == strategy
        if strategy in ("recursive", "token_window"):
            assert chunk.text == source.markdown[chunk.span["start"]:chunk.span["end"]]
        if strategy == "token_window":
            assert 0 < chunk.metadata["token_count"] <= params["token_size"]
            assert chunk.metadata["tokenizer_id"] == params["tokenizer_id"]


@pytest.mark.asyncio
async def test_persistence_round_trip(sample):
    source = await get_source(sample)
    result = await build(sample, "round-trip")
    strategy = REGISTRY.get("cdp_native", COMPACT_REV)
    params = strategy.normalize_config(defaults().strategies["cdp_native"].params)
    assert result.strategy_rev == COMPACT_STRATEGY_REV and result.params == params
    async with sample.factory.begin() as db:
        expected = await quality_build(db, Bundles(sample.store), source, strategy, params)
        repo = ChunkBuildRepository(db)
        record = await repo.get(sample.scope, result.build_id)
        assert (record.doc_id, record.markdown_id, record.strategy_rev, record.params_hash.hex()) == (
            result.doc_id, result.markdown_id, result.strategy_rev, result.params_hash,
        )
        rows, more = await repo.page(result.doc_id, result.build_id)
        assert not more and len(rows) == len(expected) == result.chunk_count == record.count
        assert await repo.count(result.doc_id, result.build_id) == len(rows)
        assert await repo.page(uuid4(), result.build_id) == ([], False)
        for row, chunk in zip(rows, expected, strict=True):
            assert (row.seq, row.text, row.sha, row.span, row.metadata_json, row.metadata_rev) == (
                chunk.seq, chunk.text, chunk.sha, chunk.span, chunk.metadata, METADATA_SCHEMA_REV,
            )


@pytest.mark.asyncio
async def test_build_validator(sample):
    source = await get_source(sample)
    result = await build(sample, "validator")
    strategy = REGISTRY.get("cdp_native", COMPACT_REV)
    params = defaults().strategies["cdp_native"].params
    identity = BuildIdentity(
        source, "cdp_native", strategy.strategy_rev, strategy.normalize_config(params), COMPACT_REV,
    )
    other = BuildIdentity(
        source, "cdp_native", strategy.strategy_rev,
        strategy.normalize_config(dict(params, target_tokens=640)), COMPACT_REV,
    )
    async with sample.factory.begin() as db:
        repo = ChunkBuildRepository(db)
        record = await repo.get(sample.scope, result.build_id)
        validator = BuildValidator(repo, Bundles(sample.store))
        manifest = await validator.validate(record, identity)
        assert manifest.id == result.build_id
        with pytest.raises(InvalidBuild):
            await validator.validate(record, other)


@pytest.mark.asyncio
async def test_history_snapshot_and_implementation_reuse(sample, monkeypatch):
    source = await get_source(sample)
    original = await historical_build(sample, source, "history-original", "token_window", TOKEN_WINDOW)
    strategy = REGISTRY.get("token_window")
    original_revision = strategy.implementation_rev
    next_revision = original_revision + ".next"
    next_identity = BuildIdentity(
        source, "token_window", strategy.strategy_rev,
        strategy.normalize_config(TOKEN_WINDOW), next_revision,
    )
    async with sample.factory.begin() as db:
        repo = ChunkBuildRepository(db)
        record = await repo.get(sample.scope, original.build_id)
        validator = BuildValidator(repo, Bundles(sample.store))
        await validator.validate_snapshot(record, source)
        with pytest.raises(InvalidBuild):
            await validator.validate(record, next_identity)

    monkeypatch.setattr(token_window_module, "TOKEN_WINDOW_IMPLEMENTATION_REV", next_revision)
    monkeypatch.setattr(TokenWindowStrategy, "implementation_rev", next_revision)
    updated = await historical_build(sample, source, "history-next", "token_window", TOKEN_WINDOW)
    assert updated.build_id != original.build_id

    async with sample.factory.begin() as db:
        repo = ChunkBuildRepository(db)
        validator = BuildValidator(repo, Bundles(sample.store))
        old_record = await repo.get(sample.scope, original.build_id)
        new_record = await repo.get(sample.scope, updated.build_id)
        assert old_record.snapshot["compute"]["implementation"] == original_revision
        assert new_record.snapshot["compute"]["implementation"] == next_revision
        await validator.validate_snapshot(old_record, source)
        await validator.validate_snapshot(new_record, source)
        new_chunks, _ = await repo.page(updated.doc_id, updated.build_id, page_size=1)
        assert new_chunks[0].metadata_json["implementation_rev"] == next_revision


@pytest.mark.asyncio
async def test_identity_and_reuse(sample):
    initial = await build(sample, "initial")
    assert (await build(sample, "initial")).build_id == initial.build_id
    assert (await build(sample, "reuse")).build_id == initial.build_id
    assert (await build(sample, "reuse")).build_id == initial.build_id
    changed = await build(sample, "changed", params={"target_tokens": 640})
    assert changed.build_id != initial.build_id and changed.params_hash != initial.params_hash
    with pytest.raises(Conflict):
        await build(sample, "reuse", params={"target_tokens": 640})
    forced = await build(sample, "forced", force=True)
    assert forced.build_id != initial.build_id and forced.params_hash == initial.params_hash
    assert (await build(sample, "forced", force=True)).build_id == forced.build_id
    async with sample.factory.begin() as db:
        repo = ChunkBuildRepository(db)
        first, _ = await repo.page(initial.doc_id, initial.build_id)
        second, _ = await repo.page(forced.doc_id, forced.build_id)
        assert [chunk.sha for chunk in first] == [chunk.sha for chunk in second]
        assert {chunk.chunk_id for chunk in first}.isdisjoint(chunk.chunk_id for chunk in second)


@pytest.mark.asyncio
async def test_pagination(sample):
    initial = await build(sample, "page", params=SMALL_NATIVE)
    other = await build(sample, "other-page", params=SMALL_NATIVE, force=True)
    path = f"{sample.builds_url}/{initial.build_id}/chunks"
    assert initial.chunk_count > 2
    seqs = []
    cursor = None
    for _ in range(initial.chunk_count):
        params = {"page_size": 2}
        if cursor is not None:
            params["cursor"] = cursor
        response = await sample.http.get(path, params=params)
        assert response.status_code == 200
        page = ChunkPage.model_validate(response.json())
        assert page.total == initial.chunk_count and page.build_id == initial.build_id
        assert 1 <= len(page.items) <= 2
        seqs.extend(chunk.seq for chunk in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break
        if len(seqs) == 2:
            foreign = await sample.http.get(
                f"{sample.builds_url}/{other.build_id}/chunks", params={"cursor": cursor},
            )
            assert foreign.status_code == 400
    assert seqs == list(range(initial.chunk_count)) and cursor is None
    assert (await sample.http.get(path, params={"page_size": 101})).status_code == 422
    assert (await sample.http.get(path, params={"cursor": "malformed"})).status_code == 400
    listing = await sample.http.get(sample.builds_url, params={"limit": 1, "offset": 1})
    assert listing.status_code == 200
    assert [item["build_id"] for item in listing.json()] == [str(initial.build_id)]


@pytest.mark.asyncio
async def test_read_api_and_auth(sample):
    result = await build(sample, "api")
    detail = f"{sample.builds_url}/{result.build_id}"
    paths = [sample.builds_url, detail, f"{detail}/chunks"]
    source = await get_source(sample)
    for sid, params in (("recursive", RECURSIVE), ("token_window", TOKEN_WINDOW)):
        old = await historical_build(sample, source, "api-" + sid, sid, params)
        legacy = f"{sample.builds_url}/{old.build_id}"
        paths.extend((legacy, f"{legacy}/chunks"))
    for path in paths:
        response = await sample.http.get(path)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    response = await sample.http.get(detail)
    assert BuildView.model_validate(response.json()) == result
    response = await sample.http.get("/api/v1/chunking/strategies")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    choice, = response.json()
    assert (choice["strategy_id"], choice["strategy_rev"]) == ("cdp_native", COMPACT_STRATEGY_REV)
    assert choice["is_default"] and choice["available"]
    assert {info.strategy_id for info in REGISTRY.list_strategies()} == {"cdp_native", "recursive", "token_window"}
    assert (await sample.http.get(sample.builds_url, params={"limit": 0})).status_code == 400
    assert (await sample.http.get(f"{sample.builds_url}/{uuid4()}")).status_code == 404
    assert (await sample.http.post(sample.builds_url, json={})).status_code == 405
    async with client(sample.factory) as anonymous:
        app = anonymous._transport.app
        app.include_router(api.router, prefix="/api/v1")
        app.dependency_overrides[storage] = lambda: sample.store
        for path in paths:
            response = await anonymous.get(path)
            assert response.status_code == 401 and response.headers["cache-control"] == "no-store"
    async with actor(sample.factory, sample.store) as (other, uid, _):
        sample.participants.append(UUID(uid))
        other._transport.app.include_router(api.router, prefix="/api/v1")
        for path in paths:
            response = await other.get(path)
            assert response.status_code == 404 and response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_failure_boundary(sample, monkeypatch):
    initial = await build(sample, "good")
    with pytest.raises(Hidden):
        await invoke(
            sample, sample.factory, uuid4(), f"{sample.test_run_id}-unknown-source", strategy_id="cdp_native",
        )
    persist = ChunkBuildRepository.persist
    attempted_build = None

    async def incomplete(repo, build_id, *args):
        nonlocal attempted_build
        attempted_build = build_id
        await persist(repo, build_id, *args)
        await repo.db.execute(
            text("DELETE FROM v5_chunks WHERE build_id=:build AND seq=0"), {"build": build_id},
        )

    with monkeypatch.context() as faults:
        faults.setattr(ChunkBuildRepository, "persist", incomplete)
        with pytest.raises(InvalidBuild):
            await build(sample, "rollback", force=True)

    assert attempted_build is not None
    async with sample.factory.begin() as db:
        repo = ChunkBuildRepository(db)
        for label in ("unknown-source", "rollback"):
            assert await repo.receipt(initial.doc_id, UUID(sample.uid), f"{sample.test_run_id}-{label}") is None
        assert await repo.get(sample.scope, attempted_build) is None
        assert await repo.count(initial.doc_id, attempted_build) == 0
        assert await repo.count(initial.doc_id, initial.build_id) == initial.chunk_count
    recovered = await build(sample, "rollback", force=True)
    assert recovered.build_id not in (initial.build_id, attempted_build)
    assert recovered.chunk_count == initial.chunk_count and recovered.validation == "passed_at_build"


@pytest.mark.asyncio
async def test_committed_build_is_visible_on_an_independent_connection():
    url = _test_database()
    test_id = uuid4().hex
    engine = create_async_engine(
        url, poolclass=NullPool, connect_args={"timeout": 5, "command_timeout": 12}
    )
    reader_engine = create_async_engine(
        url, poolclass=NullPool, connect_args={"timeout": 5, "command_timeout": 12}
    )
    writer = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    reader = async_sessionmaker(reader_engine, expire_on_commit=False, autoflush=False)
    actor_id, service_id, kb_id, doc_id = (uuid4() for _ in range(4))
    content_id, run_id, stage_id, attempt_id = (uuid4() for _ in range(4))
    parse_id, caption_id, markdown_id, build_id, version_id = (uuid4() for _ in range(5))
    content_object = uuid4()
    artifact_objects = {kind: uuid4() for kind in ("parse", "set", "markdown", "build")}
    object_prefix = f"tests/{test_id}/"
    markdown = f"# Committed {test_id}\n\nAlpha beta gamma delta.\n"
    strategy = REGISTRY.get("recursive")
    params = strategy.normalize_config(RECURSIVE)
    source = MarkdownInput(doc_id, markdown_id, markdown, sha256_bytes(markdown))
    identity = BuildIdentity(
        source, "recursive", strategy.strategy_rev, params, strategy.implementation_rev
    )
    chunks = REGISTRY.chunk("recursive", markdown, params)
    committed = False

    async def put_object(object_id, label, digest):
        generation = await db.scalar(text("SELECT nextval('storage_generation')"))
        await db.execute(text("""INSERT INTO stored_objects(
            object_id,generation,backend,object_key,object_version,checksum,size,state
        ) VALUES(:id,:generation,'local',:key,:version,:checksum,:size,'live')"""), {
            "id": object_id, "generation": generation, "key": object_prefix + label,
            "version": str(generation), "checksum": digest, "size": max(1, len(markdown)),
        })
        return generation

    try:
        async with writer.begin() as db:
            assert (await db.execute(text("SELECT current_database(),session_user,current_user"))).one() == (
                "cdp_v5_s6_check", "cdp_v5_migrator", "cdp_v5_migrator",
            )
            await db.execute(text("""INSERT INTO principals(principal_id,issuer,subject,kind,status)
                VALUES(:id,'internal',:subject,'user','active')"""), {
                "id": actor_id, "subject": f"{test_id}-actor",
            })
            await db.execute(text("""INSERT INTO principals(principal_id,issuer,subject,kind,status)
                VALUES(:id,'internal',:subject,'service','active')"""), {
                "id": service_id, "subject": f"{test_id}-service",
            })
            await db.execute(text("""INSERT INTO v5_knowledge_bases(
                kb_id,owner_id,slug,state,settings
            ) VALUES(:kb,:owner,:slug,'active',CAST('{}' AS jsonb))"""), {
                "kb": kb_id, "owner": actor_id, "slug": test_id,
            })
            content_generation = await put_object(
                content_object, "content", sha256_bytes(markdown)
            )
            await db.execute(text("""INSERT INTO contents(
                content_id,domain,sha256,size,object_id,generation,state
            ) VALUES(:content,'original',:sha,:size,:object,:generation,'verified')"""), {
                "content": content_id, "sha": sha256_bytes(markdown), "size": len(markdown),
                "object": content_object, "generation": content_generation,
            })
            await db.execute(text("""INSERT INTO kb_documents(
                kb_document_id,kb_id,content_id,creator_id,name,confidential,state,metadata
            ) VALUES(:doc,:kb,:content,:creator,:name,false,'active',CAST('{}' AS jsonb))"""), {
                "doc": doc_id, "kb": kb_id, "content": content_id, "creator": actor_id,
                "name": f"commit-{test_id}",
            })
            await db.execute(text("""INSERT INTO v5_runs(
                run_id,doc_id,actor_id,content_id,request_key,request_digest,target,mode,snapshot,
                publish_generation,run_state,publish_eligible,service_id,service_epoch,actor_epoch,
                delegated_action,completed_mask
            ) VALUES(:run,:doc,:actor,:content,:key,:digest,3,'rebuild',CAST(:snapshot AS jsonb),
                1,'succeeded',false,:service,0,0,'process',7)"""), {
                "run": run_id, "doc": doc_id, "actor": actor_id, "content": content_id,
                "key": f"commit-{test_id}", "digest": sha256_bytes(test_id),
                "snapshot": json.dumps({"compute": identity.spec}), "service": service_id,
            })
            await db.execute(text("""INSERT INTO v5_stages(
                stage_id,doc_id,run_id,step,partition,state,fp,due,priority
            ) VALUES(:stage,:doc,:run,'chunk','root','waiting',:fp,clock_timestamp(),0)"""), {
                "stage": stage_id, "doc": doc_id, "run": run_id,
                "fp": sha256_bytes(stage_id.hex),
            })
            await db.execute(text("""INSERT INTO v5_attempts(
                attempt_id,run_id,stage_id,worker_id,instance_id,fencing_token,lease_expires_at,
                heartbeat,state,progress,publication_digest,namespace
            ) VALUES(:attempt,:run,:stage,:service,:instance,1,
                clock_timestamp()+interval '1 minute',clock_timestamp(),'succeeded',100,
                :digest,:namespace)"""), {
                "attempt": attempt_id, "run": run_id, "stage": stage_id,
                "service": service_id, "instance": uuid4(), "digest": sha256_bytes(test_id),
                "namespace": f"{test_id}/fixture",
            })
            await db.execute(text("""UPDATE v5_stages SET state='succeeded',winner_id=:attempt,
                attempt_count=1,fencing_token=1 WHERE stage_id=:stage"""), {
                "attempt": attempt_id, "stage": stage_id,
            })

            specs = {
                kind: {
                    "kind": kind, "slot": "root", "implementation": "fixture",
                    "schema": f"{kind}/1", "options": {}, "model": {},
                    "source": None, "parents": [],
                }
                for kind in ("parse", "set", "markdown")
            }
            specs["build"] = identity.spec
            for kind, artifact_id in (
                ("parse", parse_id), ("set", caption_id),
                ("markdown", markdown_id), ("build", build_id),
            ):
                spec = specs[kind]
                generation = await put_object(
                    artifact_objects[kind], f"{kind}.json",
                    sha256_bytes(json.dumps(spec, sort_keys=True)),
                )
                await db.execute(text("""INSERT INTO v5_artifacts(
                    artifact_id,doc_id,producer_id,kind,slot,reuse_scope_type,reuse_scope_key,
                    input_fp,config_fp,model_fp,implementation_rev,schema_rev,snapshot,sha,size,
                    object_id,generation,state,verified_at
                ) VALUES(:id,:doc,:stage,:kind,'root','document',:doc,:i,:c,:m,:impl,:schema,
                    CAST(:snapshot AS jsonb),:sha,1,:object,:generation,'verified',
                    clock_timestamp())"""), {
                    "id": artifact_id, "doc": doc_id, "stage": stage_id, "kind": kind,
                    "snapshot": json.dumps({"compute": spec}), **fingerprints(spec),
                    "sha": sha256_bytes(json.dumps(spec, sort_keys=True)),
                    "object": artifact_objects[kind], "generation": generation,
                })
            await db.execute(text("""INSERT INTO v5_markdown_versions(
                artifact_id,doc_id,parse_id,caption_set_id
            ) VALUES(:markdown,:doc,:parse,:caption)"""), {
                "markdown": markdown_id, "doc": doc_id, "parse": parse_id, "caption": caption_id,
            })
            await db.execute(text("""INSERT INTO v5_versions(
                version_id,doc_id,run_id,publish_generation,milestone,parse_id,markdown_id,state
            ) VALUES(:version,:doc,:run,1,2,:parse,:markdown,'published')"""), {
                "version": version_id, "doc": doc_id, "run": run_id,
                "parse": parse_id, "markdown": markdown_id,
            })
            await db.execute(text("""UPDATE kb_documents SET target_run_id=:run,
                display_version_id=:version,publish_generation=1 WHERE kb_document_id=:doc"""), {
                "run": run_id, "version": version_id, "doc": doc_id,
            })
            await ChunkBuildRepository(db).persist(
                build_id, source, identity.strategy_rev, identity.params_hash, chunks,
                METADATA_SCHEMA_REV,
            )
        committed = True

        scope = SourceScope(doc_id, version_id, False, False)
        async with reader.begin() as connection:
            repo = ChunkBuildRepository(connection)
            record = await repo.get(scope, build_id)
            rows, more = await repo.page(doc_id, build_id)
            assert not more and record.build_id == build_id
            assert (record.count, record.strategy_rev) == (len(chunks), strategy.strategy_rev)
            assert record.snapshot["compute"] == identity.spec
            assert [
                (row.seq, row.text, row.sha, row.span, row.metadata_json)
                for row in rows
            ] == [
                (chunk.seq, chunk.text, chunk.sha, chunk.span, chunk.metadata)
                for chunk in chunks
            ]
    finally:
        try:
            if committed:
                async with writer.begin() as db:
                    await db.execute(text("""UPDATE kb_documents SET target_run_id=NULL,
                        display_version_id=NULL,retrieval_version_id=NULL,candidate_version_id=NULL
                        WHERE kb_document_id=:doc"""), {"doc": doc_id})
                    await db.execute(text("DELETE FROM v5_chunks WHERE build_id=:build"), {
                        "build": build_id,
                    })
                    await db.execute(text("DELETE FROM v5_chunk_builds WHERE build_id=:build"), {
                        "build": build_id,
                    })
                    await db.execute(text("DELETE FROM v5_versions WHERE version_id=:version"), {
                        "version": version_id,
                    })
                    await db.execute(text("""DELETE FROM v5_markdown_versions
                        WHERE artifact_id=:markdown"""), {"markdown": markdown_id})
                    await db.execute(text("DELETE FROM v5_artifact_inputs WHERE doc_id=:doc"), {
                        "doc": doc_id,
                    })
                    await db.execute(text("DELETE FROM v5_stage_artifacts WHERE doc_id=:doc"), {
                        "doc": doc_id,
                    })
                    await db.execute(text("DELETE FROM v5_artifacts WHERE doc_id=:doc"), {
                        "doc": doc_id,
                    })
                    await db.execute(text("""UPDATE v5_stages SET state='waiting',winner_id=NULL,
                        current_attempt_id=NULL,attempt_count=0,fencing_token=0
                        WHERE stage_id=:stage"""), {"stage": stage_id})
                    await db.execute(text("DELETE FROM v5_attempts WHERE attempt_id=:attempt"), {
                        "attempt": attempt_id,
                    })
                    await db.execute(text("DELETE FROM v5_stages WHERE stage_id=:stage"), {
                        "stage": stage_id,
                    })
                    await db.execute(text("DELETE FROM v5_runs WHERE run_id=:run"), {"run": run_id})
                    await db.execute(text("DELETE FROM kb_documents WHERE kb_document_id=:doc"), {
                        "doc": doc_id,
                    })
                    await db.execute(text("DELETE FROM contents WHERE content_id=:content"), {
                        "content": content_id,
                    })
                    await db.execute(text("""DELETE FROM stored_objects
                        WHERE object_key LIKE :prefix"""), {"prefix": object_prefix + "%"})
                    await db.execute(text("DELETE FROM v5_knowledge_bases WHERE kb_id=:kb"), {
                        "kb": kb_id,
                    })
                    for principal_id in (actor_id, service_id):
                        await db.execute(text("""DELETE FROM principals
                            WHERE principal_id=:id"""), {"id": principal_id})
                async with reader.begin() as connection:
                    remaining = await connection.scalar(text("""SELECT
                        (SELECT count(*) FROM v5_runs WHERE run_id=:run) +
                        (SELECT count(*) FROM v5_chunk_builds WHERE build_id=:build) +
                        (SELECT count(*) FROM v5_chunks WHERE build_id=:build) +
                        (SELECT count(*) FROM v5_artifacts WHERE doc_id=:doc) +
                        (SELECT count(*) FROM v5_artifact_inputs WHERE doc_id=:doc) +
                        (SELECT count(*) FROM v5_stage_artifacts WHERE doc_id=:doc) +
                        (SELECT count(*) FROM v5_markdown_versions WHERE doc_id=:doc) +
                        (SELECT count(*) FROM v5_versions WHERE doc_id=:doc) +
                        (SELECT count(*) FROM kb_documents WHERE kb_document_id=:doc) +
                        (SELECT count(*) FROM v5_knowledge_bases WHERE kb_id=:kb) +
                        (SELECT count(*) FROM contents WHERE content_id=:content) +
                        (SELECT count(*) FROM stored_objects WHERE object_key LIKE :prefix) +
                        (SELECT count(*) FROM v5_stages WHERE stage_id=:stage) +
                        (SELECT count(*) FROM v5_attempts WHERE attempt_id=:attempt) +
                        (SELECT count(*) FROM principals WHERE principal_id=:actor) +
                        (SELECT count(*) FROM principals WHERE principal_id=:service)"""), {
                        "run": run_id, "build": build_id, "doc": doc_id, "kb": kb_id,
                        "content": content_id, "prefix": object_prefix + "%",
                        "stage": stage_id, "attempt": attempt_id,
                        "actor": actor_id, "service": service_id,
                    })
                    assert remaining == 0
        finally:
            await engine.dispose()
            await reader_engine.dispose()

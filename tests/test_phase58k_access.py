"""HTTP/Worker ACL regression on an opt-in, disposable managed PG17/0045."""
from contextlib import asynccontextmanager
from hashlib import sha256
import os
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import text

from app.api import document_management, infrastructure_runtime, private_assets
from app.db.session import get_database_manager
from app.main import app
from app.services import infrastructure_configuration
from app.services.document_storage import DocumentBlobStore
from app.repositories.assets import Conflict
from app.services.document_update_worker import DocumentUpdateCoordinator, PrincipalContext, _JobAssets
from app.services.embedding_contract import Space, fingerprint
from app.services.embedding_foundation import MockEmbeddings
from app.services.infrastructure_clients import active_infrastructure
from app.services.retrieval_text import LEGACY, VERSION, project
from scripts.p3_run_worker import _worker_factory
from tests.test_phase2_knowledge_permissions import create_kb, invite
from tests.test_phase3_document_upload import FakeMinio, MemoryObject
from tests.test_phase58_pool import seed_provider
from tests.test_v5_assets import store  # noqa: F401
from tests.test_v5_identity import HEADERS, ORIGIN
from tests.test_v5_user_admin import create_account, ensure_super_admin


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("CDP_58G_ISOLATED") != "1", reason="requires disposable managed PG17")
async def test_chunk_and_markdown_acl(store, monkeypatch):
    manager = get_database_manager()
    async with manager.engine.connect() as conn:
        assert await conn.scalar(text("""SELECT current_setting('cdp.isolated', true)='phase58g'
            AND current_setting('server_version_num')::int/10000=17
            AND current_user='cdp_v5_app' AND version_num='20261220_0045' FROM alembic_version"""))
    worker, factory = await _worker_factory()
    try:
        async with worker.connect() as conn:
            assert await conn.scalar(text("SELECT current_user")) == "cdp_v5_worker"
        await seed_provider(manager)
        await exercise(manager, factory, store, monkeypatch)
    finally:
        await worker.dispose()
        await app.state.database_runtime.close()


async def projection_builds(manager, factory, coordinator, doc, store, owner, build):
    """Build two immutable input identities, without a dense index or publication."""
    service, _ = await coordinator._service_id_and_epoch()
    async with manager.engine.begin() as conn:
        assert await conn.scalar(text("SELECT subject FROM principals WHERE principal_id=:id"),
                                 dict(id=service)) == "mineru-" + service.hex
        job_id = await conn.scalar(text("SELECT job_id FROM v5_document_update_jobs WHERE document_id=:doc"),
                                   dict(doc=UUID(doc["document_id"])))
    context = await coordinator._job_context(dict(job_id=job_id, source_version_id=UUID(doc["source_version_id"])))
    scope = dict(anchor_kb_id=context["anchor_kb_id"], processing_doc_id=context["processing_doc_id"])

    async def execute(version, *, request=None, force=False):
        async with factory() as db:
            assets = _JobAssets(db, PrincipalContext(owner, context["auth_epoch"]), store, **scope)
            return await MockEmbeddings(assets).execute(
                kb_id=scope["anchor_kb_id"], doc_id=scope["processing_doc_id"], build_id=UUID(build),
                service_id=service, request_key=request or uuid4().hex,
                space=Space(9, context["binding_rev"], 2), config_rev=context["config_rev"],
                projection=version, force=force,
            )

    key = uuid4().hex
    old = await execute(LEGACY, request=key)
    with pytest.raises(Conflict):
        await execute(VERSION, request=key)
    current = await execute(VERSION)
    assert old != current
    assert await execute(LEGACY) == old
    assert await execute(VERSION) == current
    forced_key = uuid4().hex
    forced = await execute(VERSION, request=forced_key, force=True)
    assert forced not in (old, current)
    assert await execute(VERSION, request=forced_key, force=True) == forced
    assert await execute(VERSION) == forced and await execute(LEGACY) == old
    async with factory.begin() as db:
        rows = (await db.execute(text("""
            SELECT e.embedding_id,e.manifest_sha,a.input_fp,a.config_fp,a.model_fp,
                   a.snapshot->'compute' AS spec,r.publish_eligible
              FROM v5_embeddings e JOIN v5_artifacts a ON a.artifact_id=e.embedding_id
              JOIN v5_stages s ON s.stage_id=a.producer_id JOIN v5_runs r USING(run_id)
             WHERE e.build_id=:build AND a.state='verified'
        """), dict(build=UUID(build)))).all()
    records = {row.embedding_id: row for row in rows}
    assert set(records) == {old, current, forced}
    assert not any(row.publish_eligible for row in rows)
    assert len({row.input_fp for row in rows}) == len({fingerprint(row.spec) for row in rows}) == 2
    assert records[old].input_fp != records[current].input_fp == records[forced].input_fp
    assert records[old].manifest_sha != records[current].manifest_sha == records[forced].manifest_sha
    assert len({(row.config_fp, row.model_fp) for row in rows}) == 1
    before, after = (records[k].spec["source"] for k in (old, current))
    assert "projection" not in before and after["projection"]["version"] == VERSION
    assert before["total_chunk_count"] == after["total_chunk_count"]
    for prior, projected in zip(before["ordered_chunk_identity"], after["ordered_chunk_identity"], strict=True):
        assert projected == {**prior, "input_sha256": projected["input_sha256"]}
    await provider_roundtrip(factory, scope, store, owner, context, build, service)
    return {LEGACY: str(old), VERSION: str(current)}


async def provider_roundtrip(factory, scope, store, owner, context, build, service):
    """Exercise the actual ingestion gate using synthetic provider responses, never HTTP."""
    from app.services import embedding_real_contract as contract
    from app.services.embedding_provider_runtime import ProviderEmbeddings
    from app.services.retrieval_text import inputs
    from app.services.siliconflow_embedding import EmbeddingBatch, input_sha256

    async with factory.begin() as db:
        rows = (await db.execute(text("""
            SELECT text,sha,metadata AS metadata_json FROM v5_chunks WHERE build_id=:build ORDER BY seq
        """), {"build": UUID(build)})).all()

    async def execute(version):
        batch = EmbeddingBatch(contract.PROVIDER, contract.MODEL, contract.MODEL,
                               contract.REVISION, contract.REVISION_STATUS, False, False, 64,
                               input_sha256(inputs(rows, version)), tuple((1.0,)*64 for _ in rows), {}, None)
        async with factory() as db:
            assets = _JobAssets(db, PrincipalContext(owner, context["auth_epoch"]), store, **scope)
            return await ProviderEmbeddings(assets).execute(
                kb_id=scope["anchor_kb_id"], doc_id=scope["processing_doc_id"], build_id=UUID(build),
                service_id=service, request_key=uuid4().hex, batch=batch,
                checkpoint_sha256=sha256(batch.input_sha256.encode()).hexdigest(),
                space=contract.Space(64, context["binding_rev"]), config_rev=context["config_rev"],
                projection=VERSION,
            )

    with pytest.raises(ValueError, match="verified provider batch"):
        await execute(LEGACY)
    embedding = await execute(VERSION)
    async with factory.begin() as db:
        spec = await db.scalar(text("SELECT snapshot->'compute' FROM v5_artifacts WHERE artifact_id=:id"),
                               dict(id=embedding))
    assert [i["input_sha256"] for i in spec["source"]["ordered_chunk_identity"]] == [
        sha256(value.encode()).hexdigest() for value in inputs(rows)
    ]


async def exercise(manager, factory, store, monkeypatch):
    owner, employee, password = await ensure_super_admin(manager.session_factory)
    media = b"isolated image bytes"
    filename = sha256(media).hexdigest() + ".png"
    key = f"documents/{uuid4().hex}/{uuid4().hex}/images/{filename}"
    markdown = ("# Title\n\n# Authors\n\nLocal evidence.\n\n"
                f"![](http://127.0.0.1:18181/api/v1/assets/{key})\n\nFigure 1: caption.\n\n"
                + "Additional source text.\n\n" * 130)
    reads = []

    class Parser:
        async def parse(self, pdf, filename):
            assert pdf.startswith(b"%PDF-")
            return markdown, None

    class Objects(FakeMinio):
        def get_object(self, bucket, path):
            if bucket == "test-images":
                assert path == key
                reads.append(path)
                stream = MemoryObject(media)
                stream.read = lambda size: media[:size]
                return stream
            return super().get_object(bucket, path)

    client = Objects()
    blobs = DocumentBlobStore(store.root, minio_client=client, bucket="test-originals",
                              artifact_bucket="test-artifacts")

    @asynccontextmanager
    async def storage(services, **kwargs):
        assert services == ("minio",)
        runtime = SimpleNamespace(minio=lambda: client,
                                  services={"minio": [SimpleNamespace(settings=SimpleNamespace(
                                      assets_bucket="test-images"))]})
        token = active_infrastructure.set(runtime)
        try:
            yield
        finally:
            active_infrastructure.reset(token)

    monkeypatch.setitem(app.dependency_overrides, private_assets.storage, lambda: store)
    monkeypatch.setattr(infrastructure_runtime, "operation", storage)
    monkeypatch.setattr(infrastructure_configuration, "operation", storage)
    monkeypatch.setattr(document_management, "blobs", lambda api: blobs)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=ORIGIN, headers=HEADERS) as http:
        async def login(identifier, secret):
            response = await http.post("/api/v1/auth/login", json={
                "employee_id": identifier, "password": secret.get_secret_value()})
            assert response.status_code == 204

        await login(employee, password)
        kb = (await create_kb(http, "acl-" + uuid4().hex[:8], "private", False))["kb_id"]
        pdf = b"%PDF-1.7\n" + uuid4().hex.encode() + b"\n%%EOF"
        response = await http.post(
            "/api/v1/v5/documents",
            data={"kb_ids": [kb], "confidential": "false", "target_stage": "CHUNK",
                  "analyze_images": "false"},
            files={"file": ("fixture.pdf", pdf, "application/pdf")},
        )
        assert response.status_code == 201
        doc = response.json()
        coordinator = DocumentUpdateCoordinator(factory, store, blobs, adapter=None, pdf_parser=Parser())
        from app.services import structure_bundle
        with monkeypatch.context() as patch:
            def fail_repair(*args):
                raise ValueError("simulated structure failure")
            patch.setattr(structure_bundle, "prepare", fail_repair)
            assert await coordinator.run_once() is False
        async with factory.begin() as db:
            failed = (await db.execute(text("""
                SELECT j.job_id,j.state,e.details FROM v5_document_update_jobs j
                JOIN v5_document_processing_entries e USING(entry_id) WHERE j.document_id=:id
            """), dict(id=UUID(doc["document_id"])))).one()
            assert failed.state == "failed"
            assert failed.details["document_rules"]["projection"] == VERSION
        retry = await http.post(f"/api/v1/v5/tasks/runs/{failed.job_id}/retry")
        assert retry.status_code == 202
        finish = coordinator._finish_success
        observed = []

        async def check_inputs(job, token):
            from app.services.document_update_worker import DocumentWorkerError
            from app.services.retrieval_text import inputs
            stage = await coordinator._get_stage_row(job["job_id"], "CHUNK")
            for build_id in stage["artifact_ids"]:
                rows = await coordinator._input_rows(job, UUID(build_id))
                values = inputs(rows)
                assert all(value.strip() and "18181" not in value for value in values)
                observed.append(build_id)
            with pytest.raises(DocumentWorkerError):
                await coordinator._input_rows(job, uuid4())
            await finish(job, token)

        monkeypatch.setattr(coordinator, "_finish_success", check_inputs)
        assert await coordinator.run_once()
        assert observed
        async with factory.begin() as db:
            attempts = (await db.execute(text("""
                SELECT state,error_code FROM v5_document_run_attempts WHERE job_id=:job AND stage='MARKDOWN'
                ORDER BY started_at
            """), dict(job=failed.job_id))).all()
        assert [a.state for a in attempts] == ["failed", "succeeded"]
        assert attempts[0].error_code == "DOCUMENT_STRUCTURE_FAILED"
        base = "/api/v1/v5/documents/" + doc["document_id"]
        versions = (await http.get(base + "/markdown-versions")).json()
        assert versions[0]["kind"] == "mineru" and versions[0]["structure"]["version"]
        version = base + "/markdown-versions/" + versions[0]["markdown_id"]
        chunks = base + "/chunks"
        selection = dict(chunker_id="cdp_native", page_size=1)
        page = (await http.get(chunks, params=selection)).json()
        assert len(page["items"]) == 1 and page["total"] > 1
        item = page["items"][0]
        assert item["markdown_id"] == versions[0]["markdown_id"]
        assert item["metadata"]["structure_version"] == versions[0]["structure"]["version"]
        assert item["span"]["end"] > 0 and "retrieval_text" not in item
        detail = chunks + "/" + item["chunk_id"]
        build = item["build_id"]
        from app.services.lexical_index import publish, search, LexicalUnavailable
        bid = UUID(str(build))
        async with factory.begin() as db:
            did = await db.scalar(text("SELECT doc_id FROM v5_chunk_builds WHERE build_id=:id"), {"id": bid})
            pid = await db.scalar(text("SELECT projection_id FROM v5_lexical_projections "
                                       "WHERE build_id=:id AND published"), {"id": bid})
            assert pid and await publish(db, did, bid) == pid
            with pytest.raises(LexicalUnavailable):
                await publish(db, uuid4(), bid)
            await publish(db, did, bid, enabled=False)
        async with manager.engine.connect() as conn:
            with pytest.raises(LexicalUnavailable):
                await search(conn, {bid: did}, "evidence", 5)
        async with factory.begin() as db:
            assert await publish(db, did, bid) == pid
        async with manager.engine.connect() as conn:
            hits = await search(conn, {bid: did}, "evidence", 5)
            assert hits and hits[0]["bm25"] > 0 and "Local evidence" in hits[0]["text"]
            assert not await search(conn, {bid: did}, "unrelated123", 5)
            with pytest.raises(LexicalUnavailable):
                await search(conn, {bid: uuid4()}, "evidence", 5)
            assert await conn.scalar(text("""
                SELECT NOT has_table_privilege(current_user,'v5_lexical_terms','INSERT')
                   AND NOT has_column_privilege(current_user,'v5_lexical_projections','published','UPDATE')
            """))
        raw = version + "/content"
        image = version + "/images/" + filename
        q = dict(build_id=build, kb_id=kb)
        embeddings = await projection_builds(manager, factory, coordinator, doc, store, owner, build)

        async def allowed(session):
            next_page = await session.get(chunks, params={**selection, **q, "cursor": page["next_cursor"]})
            assert next_page.status_code == 200 and next_page.json()["items"][0]["seq"] > item["seq"]
            response = await session.get(detail, params=q)
            assert response.status_code == 200 and "no-store" in response.headers["cache-control"]
            data = response.json()
            assert {entry["embedding_id"] for entry in data["embeddings"]} >= set(embeddings.values())
            assert {entry["projection_version"] for entry in data["embeddings"]} == {VERSION, LEGACY}
            assert data["status"] == "preview" and data["content_verified"] is True
            assert data["projection_version"] == VERSION and data["token_count"] > 0
            assert data["retrieval_text_hash"] == sha256(data["retrieval_text"].encode()).hexdigest()
            assert "Title" in data["retrieval_text"] and "18181" not in data["retrieval_text"]
            projected, _ = project(item["text"], item["metadata"])
            assert projected != item["text"]
            for rule, embedding_id in embeddings.items():
                selected = await session.get(detail, params=dict(**q, embedding_id=embedding_id))
                assert selected.status_code == 200
                actual = selected.json()
                assert actual["status"] == "verified" and actual["content_verified"]
                assert actual["projection_version"] == rule and actual["embedding_id"] == embedding_id
                expected = item["text"] if rule == LEGACY else projected
                assert actual["retrieval_text"] == expected
                assert actual["retrieval_text_hash"] == sha256(expected.encode()).hexdigest()
            original = await session.get(raw, params=dict(raw=True, kb_id=kb))
            assert original.status_code == 200 and original.text == markdown
            normalized = await session.get(raw, params=dict(kb_id=kb))
            assert normalized.status_code == 200 and "Local evidence." in normalized.text
            result = await session.get(image, params=dict(kb_id=kb))
            assert result.status_code == 200 and result.content == media
            assert result.headers["x-content-type-options"] == "nosniff"

        async def denied(session):
            before = len(reads)
            for endpoint, params in ((detail, q), (detail, dict(**q, embedding_id=embeddings[VERSION])),
                                     (raw, dict(raw=True, kb_id=kb)), (image, dict(kb_id=kb))):
                response = await session.get(endpoint, params=params)
                assert response.status_code == 404
                assert "Local evidence" not in response.text
            assert len(reads) == before

        await allowed(http)
        for endpoint, params in (
            (detail, dict(build_id=uuid4())), (detail, dict(build_id=build, embedding_id=uuid4())),
            (chunks + "/" + str(uuid4()), q), (version + "/images/unknown.png", {}),
            (version + "/images/" + "b"*64 + ".png", {}),
            (base + "/markdown-versions/" + str(uuid4()) + "/content", {"raw": True}),
        ):
            assert (await http.get(endpoint, params=params)).status_code == 404
        assert reads == [key]

        for role in ("ADMIN", "USER"):
            member, secret = await create_account(manager.session_factory, owner, "acl", role)
            async with httpx.AsyncClient(transport=transport, base_url=ORIGIN, headers=HEADERS) as session:
                response = await session.post("/api/v1/auth/login", json={
                    "employee_id": member.employee_id, "password": secret.get_secret_value()})
                assert response.status_code == 204
                assert (await session.get(detail, params=dict(build_id=build))).status_code == 400
                await denied(session)
                await invite(http, kb, member.user_id)
                await allowed(session)
                assert (await session.get(detail, params=dict(build_id=build, kb_id=uuid4()))).status_code == 404
                await invite(http, kb, member.user_id, actions=())
                await denied(session)
        assert reads == [key] * 3
        assert (await http.post("/api/v1/auth/logout")).status_code == 204
        assert (await http.get(detail, params=q)).status_code == 401

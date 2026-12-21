"""Disposable PG17 only. Real upload, task, Worker, persisted Native chunks and context read."""
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import os
from types import SimpleNamespace as NS
from uuid import UUID, uuid4
from zipfile import ZipFile

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api import task_center
from app.services import retrieval_text, structure_bundle
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.workflow.algorithms.neighbors import Scope
from app.services.workflow.journal import Journal
from app.services.workflow.nodes import context as node
from tests.s81_pg_fixture import prepare
from tests.test_caption_parameters import CANDIDATE, assert_candidate, mock_provider
from tests.test_phase3_document_upload import FakeMinio, phase3_client, upload
from tests.test_phase2_knowledge_permissions import create_kb
from tests.test_v5_assets import store  # noqa: F401
from tests.test_v5_user_admin import ensure_super_admin
from tests.workflow_nodes.test_caption_context import exercise, included


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("CDP_S81_TEST") != "cdp-s81a-pg", reason="requires isolated PG17 fixture")
async def test_frozen_caption_to_context(store, monkeypatch):
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "CHUNK")
    database = await prepare()
    url = "postgresql+asyncpg://{}@cdp-s81a-pg/" + database
    app = create_async_engine(url.format("cdp_v5_app"))
    work = create_async_engine(url.format("cdp_v5_worker"))
    try:
        factory = async_sessionmaker(app, expire_on_commit=False, autoflush=False)
        worker = async_sessionmaker(work, expire_on_commit=False, autoflush=False)
        _, employee, secret = await ensure_super_admin(factory)
        blobs = DocumentBlobStore(store.root, minio_client=FakeMinio(), bucket="test-originals",
                                  artifact_bucket="test-artifacts")
        async with phase3_client(factory, store, employee, secret, monkeypatch, blobs) as http:
            http._transport.app.include_router(task_center.router, prefix="/api/v1")
            kb = await create_kb(http, "caption", "private", False)
            result = await upload(http, "test.pdf", b"%PDF-1.7\nsynthetic\n%%EOF",
                                  kb_ids=[kb["kb_id"]], confidential=False)
            assert result.status_code == 201, result.text
            doc = UUID(result.json()["document_id"])
            source = await check_worker(monkeypatch, store, blobs, doc, http, factory, worker)
            await check_context(monkeypatch, factory, doc, source)
    finally:
        await work.dispose()
        await app.dispose()


async def check_worker(monkeypatch, store, blobs, doc, http, factory, worker):
    image = b"offline image"
    key = f"documents/{'a'*32}/{'b'*32}/images/{sha256(image).hexdigest()}.png"
    ref = f"![](/api/v1/assets/{key})"
    lines = [ref, "图1 观测值", "## 附表", "末段是其他正文。"]
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("content_list.json", json.dumps([
            dict(type="image" if not i else "text", text=t.lstrip("# "), page_idx=6+i//2,
                 bbox=[20, 30+100*i, 870, 120+100*i]) for i, t in enumerate(lines)]))

    class Parser:
        async def parse(self, *args):
            return "\n\n".join(lines), stream.getvalue()

    sent = []
    reason = "length"

    def reply(request):
        limit = json.loads(request.content)["max_tokens"]
        sent.append(limit)
        caption = "短图注正常。" if limit == 512 else "第一条。" + "增量为三吨。" * 375 + "结束为红色。"
        return httpx.Response(200, json={"choices": [
            dict(finish_reason=reason, message=dict(role="assistant", content=caption))]})

    mock_provider(monkeypatch, reply, image)
    coordinator = DocumentUpdateCoordinator(worker, store, blobs, adapter=None, pdf_parser=Parser())
    # Seed the normal internal identity before handing off to the restricted Worker role.
    async with factory.begin() as db:
        await coordinator._internal_service(db)
        sv = await db.scalar(text("SELECT current_source_version_id FROM v5_documents WHERE document_id=:d"), {"d": doc})
    path = "/api/v1/v5/tasks/runs/"

    async def start(n=None):
        response = await http.post(path+"start", json=dict(document_id=str(doc), source_version_id=str(sv),
                                   analyze_images=True, target_stage="CHUNK",
                                   **({"vlm_max_tokens": n} if n is not None else {})))
        assert response.status_code == 202, response.text
        job = response.json()["run"]["run_id"]
        async with factory() as db:
            frozen = await db.scalar(text("""SELECT details FROM v5_document_processing_entries
                JOIN v5_document_update_jobs USING(entry_id) WHERE job_id=:j"""), {"j": UUID(job)})
            assert frozen["document_rules"]["vlm_max_tokens"] == (n or 512)
        return job

    # Admit jobs with the pre-release B4 / implicit Thinking / 512 settings,
    # then restore the release defaults before retrying the original job.
    release = structure_bundle.NEW_CAPTION_RULES
    monkeypatch.setattr(structure_bundle, "NEW_CAPTION_RULES", {})
    first = await start(2048)
    assert await coordinator.run_once() is False
    assert sent == [2048]
    async with factory() as db:
        assert not await db.scalar(text("""SELECT EXISTS(SELECT 1 FROM v5_artifacts
            WHERE snapshot->'compute'->'options' ? 'caption_identity')"""))
    reason = "stop"
    await start()
    assert await coordinator.run_once()
    monkeypatch.setattr(structure_bundle, "NEW_CAPTION_RULES", release)
    retried = await http.post(path+first+"/retry")
    assert retried.status_code == 202, retried.text
    assert retried.json()["run"]["run_id"] == first
    assert await coordinator.run_once()
    assert sent == [2048, 512, 2048]
    monkeypatch.setattr(structure_bundle, "NEW_CAPTION_RULES", {})
    for n in (2048, 512):
        await start(n)
        assert await coordinator.run_once()
    assert sent == [2048, 512, 2048]
    calls = []

    def candidate_reply(request):
        assert str(request.url) == CANDIDATE["endpoint"] + "/chat/completions"
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [
            dict(finish_reason="stop", message=dict(role="assistant", content="The line ends at 14."))]})

    model = mock_provider(monkeypatch, candidate_reply, image, **CANDIDATE)
    candidate = dict(vlm_max_tokens=2048, vlm_prompt_version="G1-P1", vlm_thinking="disabled")
    monkeypatch.setattr(structure_bundle, "NEW_CAPTION_RULES", release)
    # The user selects a model only. The server must freeze the complete P1 wire.
    request = dict(vlm_model_id=str(model["id"]), target_stage="VLM_CAPTION")
    response = await http.post(f"/api/v1/v5/documents/{doc}/regenerate-captions", json=request)
    assert response.status_code == 202, response.text
    job = response.json()["run"]["run_id"]
    async with factory() as db:
        frozen = await db.scalar(text("""SELECT details FROM v5_document_processing_entries
             JOIN v5_document_update_jobs USING(entry_id) WHERE job_id=:j"""), {"j": UUID(job)})
        assert frozen["vlm_model_id"] == str(model["id"])
        rules = frozen["document_rules"]
        assert (rules["prompt"], rules["language"], rules["vlm_max_tokens"],
                rules["vlm_thinking"], rules["vlm_temperature"]) == ("G1-P1", "en", 2048, "disabled", 0.1)
    assert await coordinator.run_once()
    assert len(calls) == 1
    assert_candidate(calls[0], image)
    async with factory() as db:
        snapshot = await db.scalar(text("""SELECT snapshot->'compute' FROM v5_artifacts
            WHERE snapshot->'compute'->'options'->>'prompt_version'='G1-P1'"""))
        assert snapshot["model"]["api_model_name"] == CANDIDATE["name"]
        options = snapshot["options"]
        assert options["vlm_max_tokens"] == 2048 and options["vlm_thinking"] == "disabled"
        assert options["vlm_temperature"] == 0.1 and options["caption_language"] == "en"

    continued = await http.post(path+job+"/continue", json=dict(target_stage="CHUNK"))
    assert continued.status_code == 202, continued.text
    child = UUID(continued.json()["run"]["run_id"])
    async with factory() as db:
        details = await db.scalar(text("""SELECT details FROM v5_document_processing_entries
             JOIN v5_document_update_jobs USING(entry_id) WHERE job_id=:j"""), {"j": child})
        assert details["vlm_model_id"] == str(model["id"])
        assert details["document_rules"] == rules
    assert await coordinator.run_once()
    assert len(calls) == 1

    # Same model, source and template. Omitted Thinking has a different identity in both directions.
    for thinking in (None, "disabled", None):
        # Replay pre-release requests alongside release defaults.
        monkeypatch.setattr(structure_bundle, "NEW_CAPTION_RULES", {} if thinking is None else release)
        response = await http.post(path+"start", json=dict(document_id=str(doc), source_version_id=str(sv),
            target_stage="VLM_CAPTION", analyze_images=True, **{**candidate, "vlm_thinking": thinking}))
        assert response.status_code == 202, response.text
        assert await coordinator.run_once()
    assert len(calls) == 2 and "thinking" not in calls[-1]
    assert calls[-1]["messages"] == calls[0]["messages"]
    return sv


async def check_context(monkeypatch, factory, doc, source):
    async with factory() as db:
        result = (await db.execute(text("""
            SELECT b.markdown_id,c.build_id,c.chunk_id,c.seq,c.text,c.sha,c.span,c.metadata
            FROM v5_chunks c JOIN v5_chunk_builds b USING(build_id)
            JOIN v5_artifacts a ON a.artifact_id=b.markdown_id
            WHERE a.snapshot->'compute'->'options'->>'vlm_max_tokens'='2048'
              AND a.snapshot->'compute'->'options'->>'prompt_version' <> 'G1-P1'
            ORDER BY c.seq
        """))).mappings().all()
    assert result
    md, build = result[0]["markdown_id"], result[0]["build_id"]
    scope = Scope(doc, source, md, build)
    rows = [dict(r) for r in result if r["build_id"] == build]
    chunks = [NS(**r) for r in rows]
    snapshot = dict(chunk_build_id=str(build), ordered_chunk_identity=[
        dict(seq=c.seq, chunk_id=str(c.chunk_id), sha256=c.sha.hex()) for c in chunks])
    retrieval_text.bind(snapshot, chunks, retrieval_text.BUDGET)
    snap = {"compute": {"source": snapshot}}

    class Access:
        @asynccontextmanager
        async def transaction(self):
            async with factory.begin() as self.db:
                yield

    owner, = [c.seq for c in chunks if c.metadata.get("deferred_vlm")]
    group = [c.seq for c in chunks if c.metadata.get("vlm_source")]
    assert len(group) >= 3 and all(chunks[i].metadata["pages"] == [7] for i in group)
    for i in [owner, *group]:
        step = await exercise(monkeypatch, scope, rows, snap, [i], api=Access(), budget=65536)
        assert {owner, *group} <= set(included(step))
        assert "第一条。" in step.data.context.preview and "结束为红色。" in step.data.context.preview
        assert step.evidence[0].chunk_id == chunks[i].chunk_id
        assert step.evidence[0].provenance.hit_chunks == [chunks[i].chunk_id]
        # Validate actual DB char_length for every merged range. Synthetic index IDs must fail.
        async with factory() as db:
            async def query(sql, **params):
                return await db.execute(text(sql), params)

            evidence = step.evidence[0]
            with pytest.raises(HTTPException) as error:
                await Journal._check_provenance(NS(query=query), evidence)
            assert error.value.detail["code"] == "INVALID_RANK_VERSION"
            ranges_only = evidence.provenance.model_copy(update={"ranks": []})
            await Journal._check_provenance(NS(query=query), evidence.model_copy(update={"provenance": ranges_only}))

    for field in ("document_id", "source_version_id", "markdown_id", "build_id"):
        stale = replace(scope, **{field: uuid4()})
        with pytest.raises(node.NodeError, match="RETRIEVAL_RESOURCE_CHANGED"):
            await exercise(monkeypatch, stale, rows, snap, [owner], api=Access())

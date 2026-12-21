"""Document AI uses a real independent Task Center job, never the vector pipeline."""
import asyncio
from contextlib import nullcontext
from datetime import datetime, timezone
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.schemas.task_center import StartRunRequest, TaskRunSummary
from app.services import document_ai_generation as generation, task_center
from app.services import document_ai, document_update_worker as worker_module, structure_bundle
from app.services.chunking import configuration as chunking
from app.services.document_stages import DocumentStage
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator, Lost, _JobCancelled
from app.services.model_registry import ModelError
from tests.test_v5_assets import store  # noqa: F401

CARD = {"title": "海岸湿地调查报告", "description": "本报告记录海岸湿地的季节性调查方法。",
        "keywords": ["海岸湿地", "季节性调查"]}


def mock_chat(monkeypatch):
    """Keep source selection, prompt sampling, ACLs and the send fence real."""
    sent = []

    async def freeze(db):
        return {"provider": "deepseek", "model": "deepseek-flash", "context_tokens": 16384,
                "prompt_id": "document-ai/1", "sampling_id": "document-markdown/1"}

    async def generate(factory, binding, messages, *, document_id, job_id, actor_id, before_send, **kwargs):
        await before_send(1)
        sent.append(job_id)
        return dict(CARD)

    monkeypatch.setattr(generation, "freeze", freeze)
    monkeypatch.setattr(generation, "generate", generate)
    return sent


def test_ai_errors_only_expose_fixed_codes():
    public = worker_module._ai_error_code
    assert public(document_ai.Blocked("RESTRICTED")) == "RESTRICTED"
    assert public(ModelError("CHAT_OUTPUT_TRUNCATED")) == "CHAT_OUTPUT_TRUNCATED"
    assert public(ModelError("untrusted body")) == "DOCUMENT_AI_GENERATION_FAILED"
    assert public(RuntimeError("UNKNOWN_RAW_TEXT")) == "DOCUMENT_AI_GENERATION_FAILED"


@pytest.mark.asyncio
async def test_ai_submission_failure_cannot_abort_publication(monkeypatch):
    """Exercise the normal control flow with fake prior stages and a mock publisher."""
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    db = SimpleNamespace(scalar=AsyncMock(return_value=0))
    factory = SimpleNamespace(begin=lambda: nullcontext(db))
    runner = DocumentUpdateCoordinator(factory, None, None, adapter=None, embeddings=[])
    job = dict(job_id=uuid4(), requested_by=uuid4(), document_id=uuid4(), source_version_id=uuid4(),
               start_stage="MARKDOWN", target_stage="PUBLISHED", run_number=1, missing=[])
    snapshot = chunking.accept(chunking.defaults())
    context = dict(processing_doc_id=uuid4(), entry_details=dict(
        document_rules=structure_bundle.BUDGET_RULES, chunk_snapshot=snapshot,
        auto_document_ai=True, analyze_images=False,
    ))
    md, build, embedding, obj = (uuid4() for _ in range(4))
    pair = dict(build_id=str(build), embedding_id=str(embedding))
    stages = {
        "MARKDOWN": dict(state="succeeded", artifact_ids=[str(md)]),
        "VLM_CAPTION": dict(state="skipped"),
        "CHUNK": dict(state="succeeded", detail=dict(builds={"cdp_native": str(build)})),
        "EMBEDDING": dict(state="succeeded", detail=dict(pairs=[dict(**pair, embedding_identity="offline")])),
        "MILVUS": dict(state="succeeded", detail=dict(resources=[dict(**pair, object_id=str(obj))])),
    }
    for method, value in (
        ("_service_id_and_epoch", (uuid4(), 1)), ("_ensure_stages_initialized", None),
        ("_check_actor_process_permission", True), ("_check_actor_publish_permission", True),
        ("_resolve_dense_anchor_actor", uuid4()), ("_check_cancelled", None), ("_heartbeat", None),
        ("_begin_stage_attempt", (uuid4(), uuid4(), 1, None)), ("_complete_stage_attempt", None),
    ):
        monkeypatch.setattr(runner, method, AsyncMock(return_value=value))
    monkeypatch.setattr(runner, "_get_stage_row", AsyncMock(side_effect=lambda _, stage: stages.get(stage)))
    events = AsyncMock()
    enqueue = AsyncMock(side_effect=ModelError("DOCUMENT_AI_MODEL_UNAVAILABLE"))
    publish = AsyncMock(return_value={uuid4(): uuid4()})
    monkeypatch.setattr(worker_module, "record_processing_event", events)
    monkeypatch.setattr(document_ai, "auto_enqueue_document_ai", enqueue)
    monkeypatch.setattr(worker_module, "DocumentPublicationService", Mock(return_value=SimpleNamespace(publish_many=publish)))
    await runner._execute_pipeline(job, context, token=uuid4())
    enqueue.assert_awaited_once()
    assert enqueue.await_args.kwargs["markdown_version_id"] == md
    publish.assert_awaited_once_with(document_id=job["document_id"], resources=[(obj, build, embedding)])
    assert [event.kwargs["event_type"] for event in events.await_args_list] == [
        "run.started", "document_ai.skipped", "index.published",
    ]


@pytest.mark.parametrize("state", ["queued", "running", "succeeded", "failed", "cancelled"])
def test_ai_is_an_independent_run_only(state):
    now = datetime.now(timezone.utc)
    job = dict(job_id=uuid4(), run_number=2, run_kind="document_ai", parent_job_id=None,
               start_stage="DOCUMENT_AI", target_stage="DOCUMENT_AI", requested_by=uuid4(),
               state=state, cancellation_requested_at=None, force_rebuild=False, attempt_count=0,
               created_at=now, started_at=None, finished_at=None, last_error=None)
    row = dict(state=state, artifact_ids=[], attempt_count=0, reused=False, reused_from_job_id=None,
               reused_from_run_number=None, started_at=None, finished_at=None, duration_ms=None,
               error_code=None, error_message=None)
    center = object.__new__(task_center.TaskCenterService)
    run = center._serialize_run(job, now, {"DOCUMENT_AI": row}, {}, is_latest=True, parent_run_number=None)
    parsed = TaskRunSummary.model_validate(run)
    assert parsed.current_stage == "DOCUMENT_AI"
    assert [s.stage for s in parsed.stages] == ["DOCUMENT_AI"]
    flags = center._compute_chain_flags(
        latest_run=run, entry_details={}, has_active_run=False, upload_target_stage="PUBLISHED",
        can_publish=True, max_open=DocumentStage.PUBLISHED,
    )
    assert flags["can_cancel"] is (state in {"queued", "running"})
    assert not any(flags["can_" + op] for op in ("continue", "retry", "reprocess", "publish", "start"))
    with pytest.raises(ValidationError):
        StartRunRequest(document_id=uuid4(), source_version_id=uuid4(), target_stage="DOCUMENT_AI")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled,error", [(None, Lost), (True, _JobCancelled)])
async def test_late_worker_is_fenced(cancelled, error):
    db = AsyncMock()
    db.scalar.return_value = cancelled
    with pytest.raises(error):
        await DocumentUpdateCoordinator._check_ai_lease(db, dict(job_id=uuid4(), lease_token=uuid4()))


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("CDP_S81_TEST") != "cdp-s81a-pg", reason="requires disposable PG17")
async def test_uploaded_markdown_ai_worker_and_task_center(store, monkeypatch):
    from tests.s81_pg_fixture import prepare
    from tests.test_phase2_knowledge_permissions import create_kb
    from tests.test_phase3_document_upload import FakeMinio, upload
    from tests.test_phase4_pipeline_task_center import TASKS, phase4_client
    from tests.test_v5_user_admin import create_account, ensure_super_admin

    database = await prepare()
    url = f"postgresql+asyncpg://cdp_v5_app@cdp-s81a-pg/{database}"
    app = create_async_engine(url)
    worker = create_async_engine(url.replace("cdp_v5_app@", "cdp_v5_worker@"))
    sessions = async_sessionmaker(app, expire_on_commit=False)
    workers = async_sessionmaker(worker, expire_on_commit=False)
    blobs = DocumentBlobStore(store.root, minio_client=FakeMinio(), bucket="originals", artifact_bucket="artifacts")
    runner = DocumentUpdateCoordinator(workers, store, blobs, adapter=None)
    sent = mock_chat(monkeypatch)
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "VLM_CAPTION")

    try:
        owner, employee, secret = await ensure_super_admin(sessions)
        async with sessions.begin() as db:
            await runner._internal_service(db)

        async with phase4_client(sessions, store, employee, secret, monkeypatch, blobs) as http:
            kb = await create_kb(http, "Wetland survey", "public", False)

            async def get(path, **params):
                response = await http.get(f"{TASKS}/{path}", params=params)
                assert response.status_code == 200, response.text
                return response.json()

            async def upload_source(name, stage="VLM_CAPTION"):
                body = (f"# Wetland survey {name}\n\nCoastal wetland monitoring methods by season. "
                        "We recorded changes in vegetation along marked transects in spring and fall.")
                response = await upload(http, name + ".md", body.encode(), kb_ids=[kb["kb_id"]],
                                        confidential=False, stage=stage)
                assert response.status_code == 201, response.text
                doc = response.json()
                assert await runner.run_once() is True
                summary = await get(f"chains/{doc['document_id']}/{doc['source_version_id']}")
                assert summary["chain"]["latest_run"]["run_id"] == doc["run_id"]
                assert summary["chain"]["status"] == "succeeded"
                return summary["chain"]

            paused = await upload_source("paused", "MARKDOWN")
            assert not paused["latest_ai_run"] and await runner.run_once() is None

            first = await upload_source("ordinary")
            queued = first["latest_ai_run"]
            assert queued["state"] == "queued" and queued["run_number"] == 2
            job = queued["run_id"]
            assert (await get("chains", stage="DOCUMENT_AI"))["items"][0]["latest_run"] == queued
            assert await runner.run_once() is True
            assert sent == [UUID(job)] and await runner.run_once() is None
            detail = await get(f"runs/{job}")
            assert detail["run"]["state"] == "succeeded"
            assert (await get(f"runs/{job}/stages"))[0]["stage"] == "DOCUMENT_AI"
            assert (await get(f"runs/{job}/attempts"))[0]["state"] == "succeeded"
            assert CARD["title"] not in str(await get(f"runs/{job}/events"))
            assert await get(f"runs/{job}/artifacts") == []
            async with sessions() as db:
                result = await db.scalar(text("SELECT result FROM v5_document_ai_runs WHERE job_id=:id"),
                                         {"id": UUID(job)})
                assert result == CARD
            for action in ("continue", "retry", "reprocess"):
                assert (await http.post(f"{TASKS}/runs/{job}/{action}", json={})).status_code == 409

            admin, password = await create_account(sessions, owner, "s83admin", role="ADMIN")
            async with phase4_client(sessions, store, admin.employee_id, password, monkeypatch, blobs) as viewer:
                history = f"/api/v1/v5/documents/{first['document_id']}/history"
                params = {"kb_id": kb["kb_id"]}
                assert (await viewer.get(f"{TASKS}/runs/{job}")).status_code == 200
                assert (await viewer.get(history, params=params)).status_code == 200
                for action in ("history", "view"):
                    grant_id = uuid4()
                    async with sessions.begin() as db:
                        await db.execute(text("""
                            INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
                            SELECT :grant,:user,processing_doc_id,:action,'deny'
                              FROM v5_documents WHERE document_id=:doc
                        """), {"grant": grant_id, "user": admin.user_id, "doc": UUID(first["document_id"]),
                               "action": action})
                    assert (await viewer.get(history, params=params)).status_code == 404
                    assert (await viewer.get(f"{TASKS}/runs/{job}")).status_code == 404
                    listing = await viewer.get(f"{TASKS}/chains", params={"stage": "DOCUMENT_AI"})
                    assert listing.status_code == 200 and listing.json()["items"] == []
                    async with sessions.begin() as db:
                        await db.execute(text("UPDATE resource_grants SET revoked_at=now() WHERE grant_id=:id"),
                                         {"id": grant_id})

            cancelled = (await upload_source("cancel"))["latest_ai_run"]["run_id"]
            assert (await http.post(f"{TASKS}/runs/{cancelled}/cancel")).status_code == 200
            assert (await get(f"runs/{cancelled}"))["run"]["state"] == "cancelled"
            assert await runner.run_once() is None and len(sent) == 1

            generate = generation.generate

            async def interrupted(*args, **kwargs):
                await generate(*args, **kwargs)
                raise asyncio.CancelledError()

            monkeypatch.setattr(generation, "generate", interrupted)
            late = await upload_source("interrupted")
            interrupted_id = late["latest_ai_run"]["run_id"]
            with pytest.raises(asyncio.CancelledError):
                await runner.run_once()
            async with workers.begin() as db:
                await db.execute(text("""
                    UPDATE v5_document_update_jobs SET heartbeat_at=now()-interval '2 minutes',
                        lease_expires_at=now()-interval '1 minute' WHERE job_id=:id
                """), {"id": UUID(interrupted_id)})
            monkeypatch.setattr(generation, "generate", generate)
            assert await runner.run_once() is False
            assert sent == [UUID(job), UUID(interrupted_id)]
            attempts = await get(f"runs/{interrupted_id}/attempts")
            assert [a["state"] for a in attempts] == ["failed", "lost"]
            assert attempts[0]["error_code"] == "UNCERTAIN"
            assert (await get(f"runs/{interrupted_id}"))["run"]["last_error"] == "UNCERTAIN"
            assert (await get(f"runs/{late['latest_run']['run_id']}"))["run"]["state"] == "succeeded"
            cancel_id = (await upload_source("inflight"))["latest_ai_run"]["run_id"]

            async def cancelled_in_flight(*args, **kwargs):
                result = await generate(*args, **kwargs)
                response = await http.post(f"{TASKS}/runs/{cancel_id}/cancel")
                assert response.status_code == 200 and response.json()["run"]["cancellation_requested"]
                return result

            monkeypatch.setattr(generation, "generate", cancelled_in_flight)
            assert await runner.run_once() is False
            assert (await get(f"runs/{cancel_id}"))["run"]["state"] == "cancelled"
            assert sent == [UUID(job), UUID(interrupted_id), UUID(cancel_id)]
            assert not await runner.run_once()
            async with sessions() as db:
                assert (await db.scalar(text("SELECT result FROM v5_document_ai_runs WHERE job_id=:id"),
                                        {"id": UUID(cancel_id)})) is None
                assert not await db.scalar(text("SELECT EXISTS (SELECT 1 FROM v5_chunks)"))
                assert not await db.scalar(text("SELECT EXISTS (SELECT 1 FROM v5_embeddings)"))
    finally:
        await worker.dispose()
        await app.dispose()

"""Uses the dedicated Phase 4 PG17 fixture, in-memory object storage and real chunkers."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db import bootstrap_runtime
from app.db.bootstrap_store import Candidate

from app.api import dynamic_configuration as management, system_settings
from app.api.infrastructure_runtime import dependencies
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.dynamic_configuration import DynamicConfiguration
from tests.test_phase4_pipeline_task_center import (
    DOCUMENTS, TASKS, FakeMinio, create_kb, create_account, ensure_super_admin, integration,
    phase4_client, store,
)

from app.services.worker_runtime_status import write_worker_instance_heartbeat

PATH = "/api/v1/settings/processing-defaults"


def test_managed_processing_routes():
    assert dependencies("PUT", PATH) == ()
    assert dependencies("POST", PATH + "/restore") == ()
    assert dependencies("POST", PATH + "/unexpected") is None


@integration
async def test_processing_defaults(app_factory, mig_factory, store, monkeypatch):
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "CHUNK")
    blobs = DocumentBlobStore(store.root, minio_client=FakeMinio(), bucket="phase57-originals",
                              artifact_bucket="phase57-artifacts")
    service = DynamicConfiguration(SimpleNamespace(engine=app_factory.kw["bind"]), None)
    monkeypatch.setattr(management, "get_dynamic_configuration", lambda: service)
    sa_id, employee, secret = await ensure_super_admin(app_factory)

    def register(http):
        app = http._transport.app
        app.include_router(management.processing_router, prefix="/api/v1")
        app.include_router(system_settings.router, prefix="/api/v1")


    first = dict(target_stage="CHUNK", analyze_images=False)
    async with phase4_client(app_factory, store, employee, secret, monkeypatch, blobs) as http:
        register(http)
        assert (await http.get(PATH)).json()["revision"] == 0
        for target in ("VLM_CAPTION", "PUBLISHED"):
            assert (await http.put(PATH, json=dict(expected_revision=0,
                settings=dict(target_stage=target, analyze_images=False)))).status_code == 422
        body = dict(expected_revision=0, settings=first)
        saved = await http.put(PATH, json=body)
        assert saved.status_code == 200, saved.text
        assert (await http.put(PATH, json=body)).status_code == 409
        assert (await http.get(PATH)).json()["settings"] == first

    for role in ("USER", "ADMIN"):
        account, pw = await create_account(app_factory, sa_id, "p57d-" + role.lower(), role=role)
        async with phase4_client(app_factory, store, account.employee_id, pw, monkeypatch, blobs) as http:
            register(http)
            for method, suffix in [("GET", ""), ("GET", "/history"), ("PUT", ""), ("POST", "/restore")]:
                assert (await http.request(method, PATH + suffix, json={})).status_code == 403
            assert (await http.get("/api/v1/settings/worker-status")).status_code == 403
            options = await http.get(DOCUMENTS + "/upload-options")
            chains = await http.get(TASKS + "/chains")
            if role == "USER":
                assert chains.status_code == 403
            else:
                assert chains.status_code == 200 and chains.json()["processing_defaults"] == first, chains.text
            assert options.json()["processing_defaults"] == first, options.text

    credentials = json.loads(Path(os.environ["CDP_USER_ADMIN_TEST_CREDENTIALS"]).read_text(encoding="utf-8-sig"))
    engine = bootstrap_runtime._temporary(Candidate(
        host="127.0.0.1", port=int(os.getenv("CDP_USER_ADMIN_TEST_PORT", "25432")),
        database=os.environ["CDP_S12_TEST_DATABASE"], username="cdp_v5_worker",
        password=credentials["worker"], ssl_mode="disable",
    ))
    worker_factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with mig_factory.begin() as db:
        await DocumentUpdateCoordinator(mig_factory, store, blobs, adapter=None)._internal_service(db)
    async with worker_factory() as db:
        assert await db.scalar(text("SELECT current_user")) == "cdp_v5_worker"
        assert not await db.scalar(text("SELECT has_table_privilege('dynamic_configuration','SELECT')"))
    async with phase4_client(app_factory, store, employee, secret, monkeypatch, blobs) as http:
        register(http)

        kb = await create_kb(http, "p57d-" + uuid4().hex[:8], "public", False)

        async def submit(**overrides):
            result = await http.post(DOCUMENTS, data=dict(kb_ids=[kb["kb_id"]], confidential="false", **overrides),
                files={"file": ("doc.md", ("# " + uuid4().hex).encode(), "text/markdown")})
            assert result.status_code == 201, result.text
            return result.json()["document_id"]

        async def snapshot(doc):
            async with app_factory() as db:
                return (await db.execute(text("""
                    SELECT j.job_id,j.state,j.target_stage,e.details,s.state AS vlm,s.attempt_count
                    FROM v5_document_update_jobs j JOIN v5_document_processing_entries e USING(entry_id)
                    JOIN v5_document_run_stages s ON s.job_id=j.job_id AND s.stage='VLM_CAPTION'
                    WHERE j.document_id=:doc ORDER BY j.run_number DESC LIMIT 1
                """), {"doc": doc})).mappings().one()

        old = await submit()
        before = await snapshot(old)
        assert before.target_stage == "CHUNK" and before.details["analyze_images"] is False
        second = dict(target_stage="MARKDOWN", analyze_images=True)
        assert (await http.put(PATH, json=dict(expected_revision=1, settings=second))).status_code == 200
        assert await snapshot(old) == before
        assert write_worker_instance_heartbeat(data_dir=store.root, worker_id="test57", shared_config_digest="a"*64)
        monkeypatch.setattr(system_settings, "get_database_manager", lambda: service.database)
        monkeypatch.setattr(system_settings, "get_config_bundle", lambda: SimpleNamespace(settings=SimpleNamespace(DATA_DIR=store.root)))
        monkeypatch.setattr(system_settings, "get_config_summary", lambda **_: {"shared_config_digest": "a"*64})
        with monkeypatch.context() as managed:
            managed.setenv("CDP_DATABASE_BOOTSTRAP", "1")
            response = await http.get("/api/v1/settings/worker-status")
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        status = response.json()
        assert status["worker"]["instance_count"] == 1 and status["worker"]["status"] == "healthy"
        assert status["tasks"]["scope"] == "v5_document_update_jobs"
        assert status["tasks"]["waiting_claim"] == 1 and status["tasks"]["waiting_retry"] == 0
        worker = DocumentUpdateCoordinator(worker_factory, store, blobs, adapter=None)
        assert await worker.run_once()
        after = await snapshot(old)
        assert (after.state, after.vlm, after.attempt_count) == ("succeeded", "skipped", 0)
        new = await submit()
        assert (await snapshot(new)).target_stage == "MARKDOWN"
        assert await worker.run_once()
        more = await http.post(f"{TASKS}/runs/{(await snapshot(new)).job_id}/continue",
                               json={"target_stage": "CHUNK"})
        assert more.status_code in (200, 201, 202), more.text
        assert await worker.run_once()
        enabled = await snapshot(new)
        assert enabled.details["analyze_images"] and enabled.attempt_count == 1
        assert enabled.state == "succeeded"
        forced = await http.post(f"{TASKS}/runs/{enabled.job_id}/reprocess",
                                 json={"target_stage": "CHUNK", "analyze_images": False})
        assert forced.status_code in (200, 201, 202), forced.text
        assert (await snapshot(new)).details["analyze_images"] is False
        assert await worker.run_once()
        assert (await snapshot(new)).state == "succeeded"
        manual = await submit(target_stage="UPLOAD")
        async with app_factory() as db:
            source = await db.scalar(text("SELECT current_source_version_id FROM v5_documents WHERE document_id=:doc"),
                                     {"doc": manual})
        started = await http.post(TASKS + "/runs/start", json=dict(document_id=manual, source_version_id=str(source)))
        assert started.status_code in (200, 201, 202), started.text
        assert (await snapshot(manual)).target_stage == "MARKDOWN"
        assert [e["revision"] for e in (await http.get(PATH + "/history")).json()] == [2, 1]
        restored = await http.post(PATH + "/restore", json=dict(expected_revision=2, source_revision=1))
        assert restored.json()["settings"] == first and restored.json()["revision"] == 3
        async with app_factory() as db:
            assert (await db.execute(text("SELECT config_id FROM dynamic_configuration"))).scalars().all() == ["infrastructure.processing"]
    await engine.dispose()

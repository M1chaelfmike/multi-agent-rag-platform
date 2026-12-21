"""Phase 4 full document processing pipeline & Task Center integration tests.

Runs against a dedicated disposable PostgreSQL 17 database (cdp_v5_phase4_*)
and optional isolated real Milvus database (CDP_PHASE4_MILVUS_URI).
Explicitly injects cdp.local.mock embedding ONLY inside test coordinator setup;
never calls external embedding providers (SiliconFlow HTTP = 0).
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import authentication as authentication_api
from app.api import document_management as document_api
from app.api import task_center as task_api
from app.api.infrastructure_runtime import dependencies
from app.db import bootstrap_runtime as runtime
from app.db import bootstrap_v5 as v5
from app.db.bootstrap_store import Candidate
from app.services.dense_milvus import MilvusDense
from app.services.document_management import mock_embedding
from app.services.document_stages import DocumentStage, StageLocked, get_max_open_stage, require_open_stage
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.embedding_foundation import MockEmbeddings
from tests.test_phase2_knowledge_permissions import create_kb, invite, kb_signed_in, set_confidential
from tests.test_phase3_document_upload import DOCUMENTS, FakeMinio, upload
from tests.test_v5_assets import store  # noqa: F401 - pytest fixture
from tests.test_v5_identity import HEADERS
from tests.test_v5_user_admin import create_account, ensure_super_admin


TASKS = "/api/v1/v5/tasks"
MINIMAL_PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


class _FakePdfParser:
    def __init__(self, text_out: str = "# Parsed PDF\n\nHello from synthetic PDF paragraph."):
        self.text_out = text_out
        self.calls = 0

    async def parse(self, pdf: bytes, filename: str) -> str:
        self.calls += 1
        return self.text_out


def test_model_driven_dimension_has_no_global_default():
    from hashlib import sha256
    from types import SimpleNamespace
    from app.services import embedding_real_contract as contract
    from app.services.index_version_contract import VectorSpaceIdentity
    from app.services.siliconflow_embedding import embed_once

    assert not hasattr(contract, "DEFAULT_DIMENSION")
    with pytest.raises(TypeError):
        contract.Space()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        embed_once(["hello"], api_key="k")  # type: ignore[call-arg]

    doc_id, build_id = uuid4(), uuid4()
    chunk = SimpleNamespace(
        chunk_id=uuid4(), build_id=build_id, doc_id=doc_id,
        seq=0, text="alpha", sha=sha256(b"alpha").digest(),
    )
    build = SimpleNamespace(build_id=build_id, doc_id=doc_id, count=1, artifact_sha=sha256(b"b").digest())
    vs_4096 = VectorSpaceIdentity.from_compute(contract.computation(build, [chunk], contract.Space(4096)))
    vs_1024 = VectorSpaceIdentity.from_compute(contract.computation(build, [chunk], contract.Space(1024)))
    assert vs_4096.dimension == 4096
    assert vs_1024.dimension == 1024
    assert vs_4096.identity != vs_1024.identity


def test_task_center_routes_admitted_in_managed_runtime():
    assert dependencies("GET", "/api/v1/v5/tasks/chains") == ()
    assert dependencies("POST", "/api/v1/v5/tasks/runs/start") == ()
    assert dependencies("POST", f"/api/v1/v5/tasks/runs/{uuid4()}/retry") == ()
    assert dependencies("POST", f"/api/v1/v5/tasks/runs/{uuid4()}/cancel") == ()


def test_max_open_stage_env_parsing(monkeypatch):
    monkeypatch.delenv("CDP_V5_MAX_OPEN_STAGE", raising=False)
    assert get_max_open_stage() == DocumentStage.UPLOAD
    with pytest.raises(StageLocked):
        require_open_stage(DocumentStage.MARKDOWN)

    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "CHUNK")
    assert get_max_open_stage() == DocumentStage.CHUNK
    assert require_open_stage(DocumentStage.CHUNK) == DocumentStage.CHUNK
    with pytest.raises(StageLocked):
        require_open_stage(DocumentStage.EMBEDDING)

    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "INVALID_VALUE")
    assert get_max_open_stage() == DocumentStage.UPLOAD


def test_task_center_stage_contract_groups_vector_index_and_allows_vlm_caption():
    from typing import get_args
    from app.schemas.task_center import ExecutableStage
    from app.services.task_center import _stage_filter_names

    assert "VLM_CAPTION" in get_args(ExecutableStage)
    assert _stage_filter_names("VECTOR_INDEX") == {"EMBEDDING", "MILVUS", "PUBLISHED"}
    assert _stage_filter_names("MILVUS") == {"MILVUS"}


def test_vector_index_target_auto_publishes_only_when_publish_is_open(monkeypatch):
    from app.services.document_stages import DocumentStage, complete_vector_target

    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    assert complete_vector_target(DocumentStage.MILVUS) == DocumentStage.PUBLISHED
    assert complete_vector_target(DocumentStage.CHUNK) == DocumentStage.CHUNK

    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "MILVUS")
    assert complete_vector_target(DocumentStage.MILVUS) == DocumentStage.MILVUS


def test_upload_with_processing_target_creates_run_automatically():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import patch
    from app.services.document_stages import DocumentStage
    from app.services.document_upload import UploadOnlyDocumentService

    calls = []

    class FakeTaskCenter:
        def __init__(self, api):
            self.api = api

        async def start_run(self, **kwargs):
            calls.append(kwargs)
            return {"run": {"run_id": uuid4(), "run_number": 1}}

    service = object.__new__(UploadOnlyDocumentService)
    service.api = SimpleNamespace()
    document_id, source_version_id = uuid4(), uuid4()
    with patch("app.services.task_center.TaskCenterService", FakeTaskCenter):
        assert asyncio.run(service._start_processing(
            document_id, source_version_id, DocumentStage.UPLOAD,
        )) is None
        run = asyncio.run(service._start_processing(
            document_id, source_version_id, DocumentStage.CHUNK,
        ))

    assert run["run_number"] == 1
    assert calls == [{
        "document_id": document_id,
        "source_version_id": source_version_id,
        "target_stage": "CHUNK",
        "start_stage": DocumentStage.MARKDOWN,
        "run_kind": "start",
        "force_rebuild": False,
    }]


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE", "")
        if not database.startswith("cdp_v5_phase4_"):
            pytest.skip("Requires dedicated Phase 4 integration database")

        async def execute():
            credentials = json.loads(
                Path(os.environ["CDP_USER_ADMIN_TEST_CREDENTIALS"]).read_text(encoding="utf-8-sig")
            )
            port = int(os.getenv("CDP_USER_ADMIN_TEST_PORT", "25432"))
            app_c = Candidate(
                host="127.0.0.1", port=port, database=database,
                username=v5.V5_APP, password=credentials["app"], ssl_mode="disable",
            )
            mig_c = Candidate(
                host="127.0.0.1", port=port, database=database,
                username=v5.V5_MIGRATOR, password=credentials["migrator"], ssl_mode="disable",
            )
            app_engine = runtime._temporary(app_c)
            mig_engine = runtime._temporary(mig_c)

            @event.listens_for(app_engine.sync_engine, "connect")
            def timeouts(connection, _):
                async def check_target(raw):
                    await raw.execute("SET lock_timeout='5s'; SET statement_timeout='30s'")
                connection.run_async(check_target)

            try:
                app_factory = async_sessionmaker(app_engine, expire_on_commit=False, autoflush=False)
                mig_factory = async_sessionmaker(mig_engine, expire_on_commit=False, autoflush=False)
                await test(app_factory, mig_factory, *args, **kwargs)
            finally:
                await app_engine.dispose()
                await mig_engine.dispose()

        asyncio.run(asyncio.wait_for(execute(), 180))

    signature = inspect.signature(test)
    run.__signature__ = signature.replace(parameters=list(signature.parameters.values())[2:])
    return run


@asynccontextmanager
async def phase4_client(factory, store, employee_id, secret, monkeypatch, blobs):
    authentication_api._window = authentication_api.LoginWindow()
    async with kb_signed_in(factory, store, employee_id, secret) as http:
        monkeypatch.setattr(document_api, "blobs", lambda _api: blobs)
        if not any(getattr(r, "path", "").startswith("/api/v1/v5/tasks") for r in http._transport.app.routes):
            http._transport.app.include_router(task_api.router, prefix="/api/v1")
        http.headers.update(HEADERS)
        yield http


@integration
async def test_phase4_full_pipeline_lifecycle_and_acl(app_factory, mig_factory, store, monkeypatch):
    from pymilvus import MilvusClient

    milvus_uri = os.environ.get("CDP_PHASE4_MILVUS_URI", "http://127.0.0.1:19530")
    milvus_token = os.environ.get("CDP_PHASE4_MILVUS_TOKEN", "")
    milvus_db = f"cdp_v5_test_{uuid4().hex}"
    mclient = MilvusClient(uri=milvus_uri, token=milvus_token, dedicated=True, timeout=30)
    mclient.create_database(milvus_db)
    adapter = MilvusDense(milvus_uri, milvus_db, token=milvus_token)

    try:
        fake_minio = FakeMinio()
        blobs = DocumentBlobStore(
            store.root, minio_client=fake_minio,
            bucket="phase4-originals", artifact_bucket="phase4-artifacts",
        )
        pdf_parser = _FakePdfParser()

        def make_worker():
            return DocumentUpdateCoordinator(
                mig_factory,
                store,
                blobs,
                adapter=adapter,
                pdf_parser=pdf_parser,
                embeddings=[mock_embedding(dimension=8, metric="cosine")],
            )

        # 1. Bootstrap users: SA, admin_a (ordinary), admin_b (confidential), user_1
        super_id, sa_emp, sa_pw = await ensure_super_admin(app_factory)
        admin_a, admin_a_pw = await create_account(app_factory, super_id, "p4-admin-a", role="ADMIN")
        admin_b, admin_b_pw = await create_account(app_factory, super_id, "p4-admin-b", role="ADMIN")
        user_1, user_1_pw = await create_account(app_factory, super_id, "p4-user-1")

        await set_confidential(app_factory, admin_b.user_id)
        async with phase4_client(app_factory, store, admin_a.employee_id, admin_a_pw, monkeypatch, blobs) as adm_a_init:
            kb_priv_a = await create_kb(adm_a_init, f"priv-a-{uuid4().hex[:8]}", "private", False)
        async with phase4_client(app_factory, store, admin_b.employee_id, admin_b_pw, monkeypatch, blobs) as adm_b_init:
            kb_priv_b = await create_kb(adm_b_init, f"priv-b-{uuid4().hex[:8]}", "private", False)
            kb_conf_b = await create_kb(adm_b_init, f"conf-b-{uuid4().hex[:8]}", "private", True)

        async with phase4_client(app_factory, store, sa_emp, sa_pw, monkeypatch, blobs) as sa:
            kb_pub = await create_kb(sa, f"pub-{uuid4().hex[:8]}", "public", False)

            # 2. Ceiling = UPLOAD: upload succeeds, start blocked, pending_start == 0, worker returns False
            monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "UPLOAD")
            up_md = await upload(sa, "hello.md", b"# Title\n\nAlpha paragraph.\n\nBeta paragraph.", kb_ids=[kb_pub["kb_id"]], confidential=False, stage="UPLOAD")
            assert up_md.status_code == 201, up_md.text
            md_doc = up_md.json()

            chains_res = await sa.get(f"{TASKS}/chains")
            assert chains_res.status_code == 200, chains_res.text
            assert chains_res.json()["stats"]["pending_start"] == 0
            assert chains_res.json()["maximum_open_stage"] == "UPLOAD"

            blocked = await sa.post(f"{TASKS}/runs/start", json={
                "document_id": md_doc["document_id"],
                "source_version_id": md_doc["source_version_id"],
                "target_stage": "MARKDOWN",
            })
            assert blocked.status_code == 409, blocked.text
            assert await make_worker().run_once() is False

            # Scenario F: duplicate SHA256 rejected
            dup = await upload(sa, "dup.md", b"# Title\n\nAlpha paragraph.\n\nBeta paragraph.", kb_ids=[kb_pub["kb_id"]], confidential=False, stage="UPLOAD")
            assert dup.status_code == 409, dup.text

            # 3. Raise ceiling to PUBLISHED for full pipeline E2E
            monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")

            # Scenario B + C: MD doc staged processing R1 -> CHUNK, R2 continue -> PUBLISHED (reusing MD & CHUNK)
            start_r1 = await sa.post(f"{TASKS}/runs/start", json={
                "document_id": md_doc["document_id"],
                "source_version_id": md_doc["source_version_id"],
                "target_stage": "CHUNK",
            })
            assert start_r1.status_code == 202, start_r1.text
            r1 = start_r1.json()["run"]
            assert r1["run_number"] == 1
            assert r1["target_stage"] == "CHUNK"

            assert await make_worker().run_once() is True
            assert pdf_parser.calls == 0  # MD never calls PDF parser

            r1_detail = (await sa.get(f"{TASKS}/runs/{r1['run_id']}")).json()
            assert r1_detail["run"]["state"] == "succeeded"
            assert r1_detail["upload_target_stage"] == "UPLOAD"  # immutable!
            r1_stages = {s["stage"]: s for s in r1_detail["run"]["stages"]}
            assert r1_stages["UPLOAD"]["state"] == "pre_completed"
            assert r1_stages["MARKDOWN"]["state"] == "succeeded"
            assert r1_stages["CHUNK"]["state"] == "succeeded"
            assert r1_stages["EMBEDDING"]["state"] == "uninvolved"

            r1_arts = (await sa.get(f"{TASKS}/runs/{r1['run_id']}/artifacts")).json()
            r1_md_ids = {a["artifact_id"] for a in r1_arts if a["artifact_type"] == "markdown"}
            r1_cb_ids = {a["artifact_id"] for a in r1_arts if a["artifact_type"] == "chunk_build"}
            assert len(r1_md_ids) == 1
            assert len(r1_cb_ids) == 1

            # Continue R1 -> R2 (PUBLISHED)
            cont_r2 = await sa.post(f"{TASKS}/runs/{r1['run_id']}/continue", json={"target_stage": "PUBLISHED"})
            assert cont_r2.status_code == 202, cont_r2.text
            r2 = cont_r2.json()["run"]
            assert r2["run_number"] == 2
            assert r2["run_kind"] == "continue"
            assert r2["parent_run_number"] == 1

            assert await make_worker().run_once() is True
            r2_detail = (await sa.get(f"{TASKS}/runs/{r2['run_id']}")).json()
            assert r2_detail["run"]["state"] == "succeeded"
            r2_stages = {s["stage"]: s for s in r2_detail["run"]["stages"]}
            assert r2_stages["MARKDOWN"]["state"] == "reused"
            assert r2_stages["MARKDOWN"]["reused_from_run_number"] == 1
            assert r2_stages["CHUNK"]["state"] == "reused"
            assert r2_stages["CHUNK"]["reused_from_run_number"] == 1
            assert r2_stages["EMBEDDING"]["state"] == "succeeded"
            assert r2_stages["MILVUS"]["state"] == "succeeded"
            assert r2_stages["PUBLISHED"]["state"] == "succeeded"

            r2_arts = (await sa.get(f"{TASKS}/runs/{r2['run_id']}/artifacts")).json()
            assert {a["artifact_id"] for a in r2_arts if a["artifact_type"] == "markdown"} == r1_md_ids
            assert {a["artifact_id"] for a in r2_arts if a["artifact_type"] == "chunk_build"} == r1_cb_ids

            # Scenario E: Reprocess R2 from MARKDOWN -> CHUNK creates R3 with NEW artifacts, keeping R1 untouched
            reproc_r3 = await sa.post(f"{TASKS}/runs/{r2['run_id']}/reprocess", json={
                "start_stage": "MARKDOWN",
                "target_stage": "CHUNK",
            })
            assert reproc_r3.status_code == 202, reproc_r3.text
            r3 = reproc_r3.json()["run"]
            assert r3["run_number"] == 3
            assert r3["run_kind"] == "reprocess"
            assert await make_worker().run_once() is True

            r3_arts = (await sa.get(f"{TASKS}/runs/{r3['run_id']}/artifacts")).json()
            r3_md_ids = {a["artifact_id"] for a in r3_arts if a["artifact_type"] == "markdown"}
            assert r3_md_ids != r1_md_ids  # new immutable markdown artifact!

            # Scenario A + D: PDF doc + failure on EMBEDDING Attempt 1 + in-place Retry Attempt 2
            up_pdf = await upload(sa, "paper.pdf", MINIMAL_PDF, kb_ids=[kb_pub["kb_id"]], confidential=False, stage="PUBLISHED")
            assert up_pdf.status_code == 201, up_pdf.text
            pdf_doc = up_pdf.json()

            # A processing target on upload schedules the first run atomically.
            queued_pdf = (await sa.get(f"{TASKS}/runs/{pdf_doc['run_id']}")).json()
            pdf_run = queued_pdf["run"]
            assert pdf_run["state"] == "queued" and pdf_run["target_stage"] == "PUBLISHED"
            assert queued_pdf["source_version_id"] == pdf_doc["source_version_id"]

            orig_exec = MockEmbeddings.execute
            call_counter = {"n": 0}

            async def flaky_exec(self, *a, **kw):
                call_counter["n"] += 1
                if call_counter["n"] == 1:
                    raise RuntimeError("injected embedding transient failure")
                return await orig_exec(self, *a, **kw)

            monkeypatch.setattr(MockEmbeddings, "execute", flaky_exec)
            assert await make_worker().run_once() is False
            assert pdf_parser.calls == 1

            failed_detail = (await sa.get(f"{TASKS}/runs/{pdf_run['run_id']}")).json()
            assert failed_detail["run"]["state"] == "failed"

            # Retry in-place (same run_id & run_number)
            monkeypatch.setattr(MockEmbeddings, "execute", orig_exec)
            retried = await sa.post(f"{TASKS}/runs/{pdf_run['run_id']}/retry")
            assert retried.status_code == 202, retried.text
            assert retried.json()["run"]["run_id"] == pdf_run["run_id"]
            assert retried.json()["run"]["run_number"] == pdf_run["run_number"]

            assert await make_worker().run_once() is True
            assert pdf_parser.calls == 1  # upstream MARKDOWN NOT re-run!

            ok_detail = (await sa.get(f"{TASKS}/runs/{pdf_run['run_id']}")).json()
            assert ok_detail["run"]["state"] == "succeeded"
            attempts = (await sa.get(f"{TASKS}/runs/{pdf_run['run_id']}/attempts")).json()
            emb_attempts = sorted([a for a in attempts if a["stage"] == "EMBEDDING"], key=lambda x: x["attempt_number"])
            assert len(emb_attempts) == 2
            assert emb_attempts[0]["state"] == "failed"
            assert emb_attempts[1]["state"] == "succeeded"

            # History tab merges upload + immutable failed + succeeded events
            hist = (await sa.get(f"{DOCUMENTS}/{pdf_doc['document_id']}/history")).json()
            kinds = [e["kind"] for e in hist]
            assert "upload" in kinds
            assert "stage.failed" in kinds
            assert "stage.succeeded" in kinds
            assert "index.published" in kinds

            # Cancellation while queued
            up_cancel = await upload(sa, "cancel.md", b"# Cancel me", kb_ids=[kb_pub["kb_id"]], confidential=False, stage="MARKDOWN")
            c_doc = up_cancel.json()
            assert up_cancel.status_code == 201
            c_run = (await sa.get(f"{TASKS}/runs/{c_doc['run_id']}")).json()["run"]
            assert c_run["state"] == "queued" and c_run["target_stage"] == "MARKDOWN"
            cancel_res = await sa.post(f"{TASKS}/runs/{c_run['run_id']}/cancel")
            assert cancel_res.status_code == 200
            assert cancel_res.json()["run"]["state"] == "cancelled"
            assert await make_worker().run_once() is None

            # Scenario G: Multi-KB document in kb_priv_a + kb_priv_b
            up_multi = await upload(sa, "shared.md", b"# Shared\n\nAcross two private KBs.", kb_ids=[kb_priv_a["kb_id"], kb_priv_b["kb_id"]], confidential=False, stage="UPLOAD")
            assert up_multi.status_code == 201
            multi_doc = up_multi.json()

            # Confidential doc in kb_conf_b
            up_conf = await upload(sa, "secret.md", b"# Top Secret", kb_ids=[kb_conf_b["kb_id"]], confidential=True, stage="MARKDOWN")
            assert up_conf.status_code == 201
            conf_doc = up_conf.json()
            conf_run = (await sa.get(f"{TASKS}/runs/{conf_doc['run_id']}")).json()["run"]
            assert conf_run["state"] == "queued" and conf_run["target_stage"] == "MARKDOWN"
            assert await make_worker().run_once() is True

        # Scenario G & H: admin_a (ordinary, manages kb_priv_a + kb_pub, NOT kb_priv_b or kb_conf_b)
        async with phase4_client(app_factory, store, admin_a.employee_id, admin_a_pw, monkeypatch, blobs) as adm_a:
            # Cannot publish shared doc because lacks kb_priv_b management
            deny_pub = await adm_a.post(f"{TASKS}/runs/start", json={
                "document_id": multi_doc["document_id"],
                "source_version_id": multi_doc["source_version_id"],
                "target_stage": "PUBLISHED",
            })
            assert deny_pub.status_code == 403, deny_pub.text
            assert "PRIV" not in deny_pub.text.upper() or "PUBLISH_PERMISSION_INSUFFICIENT" in deny_pub.text

            # MILVUS auto-publishes when PUBLISHED is open. The same ACL must apply.
            denied = await adm_a.post(f"{TASKS}/runs/start", json={
                "document_id": multi_doc["document_id"],
                "source_version_id": multi_doc["source_version_id"],
                "target_stage": "MILVUS",
            })
            assert denied.status_code == 403
            monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "MILVUS")
            ok_milvus = await adm_a.post(f"{TASKS}/runs/start", json={
                "document_id": multi_doc["document_id"],
                "source_version_id": multi_doc["source_version_id"],
                "target_stage": "MILVUS",
            })
            assert ok_milvus.status_code == 202, ok_milvus.text
            assert ok_milvus.json()["run"]["target_stage"] == "MILVUS"
            assert await make_worker().run_once() is True

            # Cannot see confidential doc in list or direct ID (404)
            a_chains = (await adm_a.get(f"{TASKS}/chains")).json()["items"]
            assert all(c["document_id"] != conf_doc["document_id"] for c in a_chains)
            assert (await adm_a.get(f"{TASKS}/runs/{conf_run['run_id']}")).status_code == 404
            assert (await adm_a.get(f"{TASKS}/runs/{conf_run['run_id']}/events")).status_code == 404
            assert (await adm_a.get(f"{TASKS}/runs/{conf_run['run_id']}/artifacts")).status_code == 404

        monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
        # SA publishes multi-KB doc -> independent IndexVersions in both kb_priv_a and kb_priv_b sharing StoredObject
        async with phase4_client(app_factory, store, sa_emp, sa_pw, monkeypatch, blobs) as sa:
            pub_multi = await sa.post(f"{TASKS}/runs/start", json={
                "document_id": multi_doc["document_id"],
                "source_version_id": multi_doc["source_version_id"],
                "target_stage": "PUBLISHED",
            })
            assert pub_multi.status_code == 202, pub_multi.text
            assert await make_worker().run_once() is True

        async with mig_factory() as db:
            kbs_published = list((await db.execute(text("""
                SELECT DISTINCT iv.kb_id
                  FROM v5_index_current_versions cv
                  JOIN v5_dense_index_versions iv ON iv.index_version_id=cv.index_version_id
                  JOIN v5_index_version_resources r ON r.index_version_id=iv.index_version_id
                  JOIN v5_documents d ON d.processing_doc_id=r.doc_id
                 WHERE d.document_id=:doc
            """), {"doc": UUID(multi_doc["document_id"])})).scalars().all())
            assert UUID(kb_priv_a["kb_id"]) in kbs_published
            assert UUID(kb_priv_b["kb_id"]) in kbs_published

        # Scenario H: USER blocked (403)
        async with phase4_client(app_factory, store, user_1.employee_id, user_1_pw, monkeypatch, blobs) as usr:
            assert (await usr.get(f"{TASKS}/chains")).status_code == 403
            assert (await usr.get(f"{TASKS}/runs/{pdf_run['run_id']}")).status_code == 403

        # Scenario H: admin_b (confidential) can see conf_doc
        async with phase4_client(app_factory, store, admin_b.employee_id, admin_b_pw, monkeypatch, blobs) as adm_b:
            assert (await adm_b.get(f"{TASKS}/runs/{conf_run['run_id']}")).status_code == 200
    finally:
        adapter.close()
        try:
            mclient.using_database(milvus_db)
            for col in mclient.list_collections():
                mclient.drop_collection(col)
            mclient.using_database("default")
            mclient.drop_database(milvus_db)
        except Exception:
            pass
        mclient.close()

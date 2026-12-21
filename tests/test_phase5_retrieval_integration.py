"""Phase 5 isolated integration test: real PG17 + isolated Milvus + mock profile.

Requires:
- CDP_S12_TEST_DATABASE=cdp_v5_phase5_*
- CDP_USER_ADMIN_TEST_CREDENTIALS JSON with app/migrator passwords
- CDP_PHASE5_MILVUS_URI pointing to an isolated Milvus server for Phase 5
- Phase 5.9 runs separately on fresh cdp_v5_phase5_modes* PG with an
  in-memory dense adapter. Select ::test_phase59_retrieval_modes alone.

The test never writes to Preview data. It creates and removes a unique
cdp_v5_test_<32hex> Milvus database.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from pymilvus import MilvusClient
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import authentication as authentication_api
from app.api import document_management as document_api
from app.api import task_center as task_api
from app.api import v5_retrieval as retrieval_api
from app.db import bootstrap_runtime as runtime
from app.db import bootstrap_v5 as v5
from app.db.bootstrap_store import Candidate
from app.services.dense_milvus import MilvusDense
from app.services.document_management import mock_embedding
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.embedding_foundation import MockEmbeddings
from tests.test_phase2_knowledge_permissions import create_kb, kb_signed_in
from tests.test_phase3_document_upload import FakeMinio, upload
from tests.test_v5_assets import store  # noqa: F401 - pytest fixture
from tests.test_v5_identity import HEADERS
from tests.test_v5_user_admin import create_account, ensure_super_admin


TASKS = "/api/v1/v5/tasks"
DOCUMENTS_API = "/api/v1/v5/documents"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE", "")
        if not database.startswith("cdp_v5_phase5_"):
            pytest.skip("Requires dedicated Phase 5 integration database")

        async def execute():
            credentials = json.loads(
                Path(os.environ["CDP_USER_ADMIN_TEST_CREDENTIALS"]).read_text(
                    encoding="utf-8-sig",
                )
            )
            port = int(os.getenv("CDP_USER_ADMIN_TEST_PORT", "25432"))
            pg_host = os.getenv("CDP_PHASE5_PG_HOST", "127.0.0.1")
            app_c = Candidate(
                host=pg_host, port=port, database=database,
                username=v5.V5_APP, password=credentials["app"], ssl_mode="disable",
            )
            mig_c = Candidate(
                host=pg_host, port=port, database=database,
                username=v5.V5_MIGRATOR, password=credentials["migrator"],
                ssl_mode="disable",
            )
            app_engine = runtime._temporary(app_c)
            mig_engine = runtime._temporary(mig_c)

            @event.listens_for(app_engine.sync_engine, "connect")
            def timeouts(connection, _):
                async def check_target(raw):
                    await raw.execute(
                        "SET lock_timeout='5s'; SET statement_timeout='60s'"
                    )
                connection.run_async(check_target)

            try:
                app_factory = async_sessionmaker(
                    app_engine, expire_on_commit=False, autoflush=False,
                )
                mig_factory = async_sessionmaker(
                    mig_engine, expire_on_commit=False, autoflush=False,
                )
                await test(app_factory, mig_factory, *args, **kwargs)
            finally:
                await app_engine.dispose()
                await mig_engine.dispose()

        asyncio_run(asyncio_wait_for(execute(), 240))

    signature = inspect.signature(test)
    run.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[2:],
    )
    return run


def asyncio_run(coroutine):
    import asyncio
    return asyncio.run(coroutine)


def asyncio_wait_for(coroutine, timeout):
    import asyncio
    return asyncio.wait_for(coroutine, timeout)


@asynccontextmanager
async def phase5_client(factory, storage, employee_id, secret, monkeypatch, blobs):
    authentication_api._window = authentication_api.LoginWindow()
    async with kb_signed_in(factory, storage, employee_id, secret) as http:
        monkeypatch.setattr(document_api, "blobs", lambda _api: blobs)
        app = http._transport.app
        paths = {getattr(route, "path", "") for route in app.routes}
        if "/api/v1/v5/tasks/chains" not in paths:
            app.include_router(task_api.router, prefix="/api/v1")
        if "/api/v1/v5/retrieval/console/options" not in paths:
            app.include_router(retrieval_api.router, prefix="/api/v1")
        http.headers.update(HEADERS)
        yield http


async def seed_mock_profile(mig_factory, dimension: int = 8):
    model_id = uuid4()
    reranker_id = uuid4()
    metadata = {
        "dimension": dimension,
        "embedding_identity": "mock:sha256:1",
        "embedding_revision": "cdp-mock-sha256/1",
        "embedding_metric": "cosine",
        "embedding_options": {
            "target_space": "mock-only/1",
            "binding_rev": 0,
            "metric": "cosine",
            "shard_size": 128,
        },
    }
    async with mig_factory.begin() as db:
        await db.execute(text("""
            INSERT INTO model_registry(
                id,provider_id,api_model_name,display_name,capability,origin,
                enabled,visible,is_default,verification_status,verified_at,
                verified_policy,model_metadata
            ) VALUES(
                :id,'local','counter','Phase 5 Mock Counter','embedding','user',
                true,true,false,'verified',clock_timestamp(),:policy,
                CAST(:metadata AS jsonb)
            )
        """), {
            "id": model_id,
            "policy": "phase5-test-policy".ljust(64, " "),
            "metadata": json.dumps(metadata, separators=(",", ":")),
        })
        await db.execute(text("""
            INSERT INTO model_registry(
                id,provider_id,api_model_name,display_name,capability,origin,
                enabled,visible,is_default,verification_status,verified_at,
                verified_policy,model_metadata
            ) VALUES(
                :id,'local','phase5-mock-reranker','Phase 5 Mock Reranker',
                'reranker','user',true,true,false,'verified',
                clock_timestamp(),:policy,'{}'::jsonb
            )
        """), {
            "id": reranker_id,
            "policy": "phase5-test-policy".ljust(64, " "),
        })
        await db.execute(text("""
            INSERT INTO system_default_models(
                singleton,kb_provider_id,kb_embedding_model_id,
                kb_reranker_model_id,kb_explicit,kb_reranker_provider_id,kb_reranker_explicit,
                row_version
            ) VALUES(true,'local',:model_id,:reranker_id,true,'local',true,1)
            ON CONFLICT(singleton) DO UPDATE SET
                kb_provider_id='local',
                kb_embedding_model_id=EXCLUDED.kb_embedding_model_id,
                kb_reranker_model_id=EXCLUDED.kb_reranker_model_id,
                kb_reranker_provider_id=EXCLUDED.kb_reranker_provider_id,
                kb_reranker_explicit=true,
                kb_explicit=true,
                row_version=system_default_models.row_version+1,
                updated_at=clock_timestamp()
        """), {"model_id": model_id, "reranker_id": reranker_id})
    return model_id


async def update_mock_dimension(mig_factory, model_id, dimension: int):
    async with mig_factory.begin() as db:
        await db.execute(text("""
            UPDATE model_registry
               SET model_metadata=jsonb_set(
                       model_metadata,'{dimension}',to_jsonb(CAST(:dim AS integer))
                   ),
                   row_version=row_version+1,
                   updated_at=clock_timestamp()
             WHERE id=:id
        """), {"id": model_id, "dim": dimension})


async def upload_and_process(
    http,
    worker,
    mig_factory,
    name: str,
    content: str,
    kb_ids: list[str],
    *,
    confidential: bool = False,
    stage: str = "PUBLISHED",
    chunkers: list[str] | None = None,
):
    response = await upload(
        http, name, content.encode("utf-8"),
        kb_ids=kb_ids, confidential=confidential, stage=stage,
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    run_id = payload.get("run_id")
    if not run_id:
        started = await http.post(f"{TASKS}/runs/start", json={
            "document_id": payload["document_id"],
            "source_version_id": payload["source_version_id"],
            "target_stage": stage,
        })
        assert started.status_code == 202, started.text
        run_id = started.json()["run"]["run_id"]
    if chunkers is not None:
        pairs = [
            {"chunker_id": chunker, "embedding_identity": "mock:sha256:1"}
            for chunker in chunkers
        ]
        async with mig_factory.begin() as db:
            await db.execute(text("""
                UPDATE v5_document_update_jobs
                   SET missing=CAST(:missing AS jsonb)
                 WHERE job_id=:job
            """), {
                "job": run_id,
                "missing": json.dumps(pairs, separators=(",", ":")),
            })
    assert await worker.run_once() is True
    return payload, run_id


def _drop_milvus_database(uri: str, token: str, database: str) -> None:
    client = MilvusClient(uri=uri, token=token, dedicated=True, timeout=30)
    try:
        if database in client.list_databases(timeout=30):
            scoped = MilvusClient(
                uri=uri, db_name=database, token=token,
                dedicated=True, timeout=30,
            )
            try:
                for collection in scoped.list_collections(timeout=30):
                    scoped.drop_collection(collection, timeout=30)
            finally:
                scoped.close()
            client.drop_database(database, timeout=30)
    finally:
        client.close()


@integration
async def test_phase5_retrieval_console_freshness_and_incremental_refresh(
    app_factory, mig_factory, store, monkeypatch,
):
    uri = os.environ.get("CDP_PHASE5_MILVUS_URI", "http://127.0.0.1:19530")
    token = os.environ.get("CDP_PHASE5_MILVUS_TOKEN", "")
    milvus_db = f"cdp_v5_test_{uuid4().hex}"
    admin = MilvusClient(uri=uri, token=token, dedicated=True, timeout=30)
    admin.create_database(milvus_db, timeout=30)
    admin.close()
    monkeypatch.setenv("CDP_MILVUS_URI", uri)
    monkeypatch.setenv("CDP_MILVUS_TOKEN", token)
    monkeypatch.setenv("CDP_V5_DENSE_DATABASE", milvus_db)
    adapter = MilvusDense(uri, milvus_db, token=token)
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    blobs = DocumentBlobStore(
        store.root,
        minio_client=FakeMinio(),
        bucket="phase5-originals",
        artifact_bucket="phase5-artifacts",
    )

    def make_worker():
        return DocumentUpdateCoordinator(
            mig_factory,
            store,
            blobs,
            adapter=adapter,
            embeddings=[mock_embedding(dimension=8, metric="cosine")],
        )

    try:
        model_id = await seed_mock_profile(mig_factory, dimension=8)
        super_id, sa_emp, sa_pw = await ensure_super_admin(app_factory)
        admin_a, admin_a_pw = await create_account(
            app_factory, super_id, "p5-admin-a", role="ADMIN",
        )
        user_u, user_u_pw = await create_account(
            app_factory, super_id, "p5-user-u",
        )

        async with phase5_client(
            app_factory, store, sa_emp, sa_pw, monkeypatch, blobs,
        ) as sa:
            kb_public = await create_kb(
                sa, f"p5-public-{uuid4().hex[:8]}", "public", False,
            )
            kb_private = await create_kb(
                sa, f"p5-private-{uuid4().hex[:8]}", "private", False,
            )

            doc_a, _run_a = await upload_and_process(
                sa, make_worker(), mig_factory, "shared-a.md",
                "# Shared A\n\nAlpha one paragraph.\n\nAlpha two paragraph.\n\n"
                "Alpha three paragraph.\n\nAlpha four paragraph.",
                [kb_public["kb_id"], kb_private["kb_id"]],
                chunkers=None,
            )
            doc_b, _run_b = await upload_and_process(
                sa, make_worker(), mig_factory, "doc-b.md",
                "# Doc B\n\nBeta only paragraph.",
                [kb_public["kb_id"]], chunkers=["cdp_native"],
            )
            doc_c, _run_c = await upload_and_process(
                sa, make_worker(), mig_factory, "doc-c.md",
                "# Doc C\n\nGamma private paragraph.",
                [kb_private["kb_id"]], chunkers=["cdp_native"],
            )
            doc_f, _run_f = await upload_and_process(
                sa, make_worker(), mig_factory, "doc-f.md",
                "# Confidential F\n\nSecret paragraph.",
                [kb_public["kb_id"]], confidential=True,
                chunkers=["cdp_native"],
            )
            doc_d, _run_d = await upload_and_process(
                sa, make_worker(), mig_factory, "doc-d.md",
                "# Missing Embedding\n\nNo vectors yet.",
                [kb_public["kb_id"]], stage="CHUNK",
                chunkers=["cdp_native"],
            )

            # New admission defaults cannot change a published identity or its pointers.
            from types import SimpleNamespace
            from app.services.chunking import configuration as chunking
            from app.services.dynamic_configuration import DynamicConfiguration

            policy = DynamicConfiguration(SimpleNamespace(engine=app_factory.kw["bind"]), None)
            async with app_factory() as db:
                active = (await db.execute(text("SELECT * FROM v5_index_current_versions ORDER BY index_version_id"))).all()
                rev, settings = await chunking.load(db)
            assert active
            assert list(settings.strategies) == ["cdp_native"]
            original = settings.strategies["cdp_native"].params["target_tokens"]
            settings.strategies["cdp_native"].params["target_tokens"] = original + 1
            await chunking.save(policy, chunking.Save(expected_revision=rev, settings=settings), sa_emp)
            async with app_factory() as db:
                current = (await db.execute(text("SELECT * FROM v5_index_current_versions ORDER BY index_version_id"))).all()
                assert current == active
            options = (await sa.get(f"{DOCUMENTS_API}/configurations")).json()
            assert "recursive" not in {item["strategy_id"] for item in options["chunkers"]}

            # --- Document Retrieval ---
            options_res = await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/retrieval/options",
                params={"kb_id": kb_public["kb_id"]},
            )
            assert options_res.status_code == 200, options_res.text
            options = options_res.json()
            assert options["default_profile"]["dimension"] == 8
            assert options["freshness"]["status"] == "CURRENT"
            assert len(options["builds"]) == 1
            assert options["builds"][0]["strategy_revision"] == "1+s7.9f1.2"
            native_build = next(
                item for item in options["builds"]
                if item["strategy_id"] == "cdp_native"
                and item["is_effective"]
            )
            embeds_res = await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/retrieval/builds/"
                f"{native_build['build_id']}/embeddings",
                params={"kb_id": kb_public["kb_id"]},
            )
            assert embeds_res.status_code == 200, embeds_res.text
            embedding_items = embeds_res.json()["items"]
            assert embedding_items
            assert all(item["searchable"] for item in embedding_items)
            assert all(item["dimension"] == 8 for item in embedding_items)
            selected_embedding = embedding_items[0]
            search_res = await sa.post(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/retrieval/search",
                json={
                    "kb_id": kb_public["kb_id"],
                    "build_id": native_build["build_id"],
                    "embedding_id": selected_embedding["embedding_id"],
                    "query": "Alpha paragraph retrieval",
                    "top_k": 10,
                    "top_n": 3,
                    "rerank": False,
                },
            )
            assert search_res.status_code == 200, search_res.text
            doc_search = search_res.json()
            assert 1 <= len(doc_search["items"]) <= 3
            assert all(
                item["document_id"] == doc_a["document_id"]
                for item in doc_search["items"]
            )
            assert len({
                item["chunk_id"] for item in doc_search["items"]
            }) == len(doc_search["items"])

            missing_options = (await sa.get(
                f"{DOCUMENTS_API}/{doc_d['document_id']}/retrieval/options",
                params={"kb_id": kb_public["kb_id"]},
            )).json()
            assert missing_options["builds"] == []
            assert missing_options["freshness"]["effective_build_count"] == 1
            assert missing_options["freshness"]["missing_embedding_count"] == 1

            async with mig_factory() as db:
                known_chunk = (await db.execute(text("""
                    SELECT c.chunk_id,c.text
                      FROM v5_chunks c
                      JOIN v5_chunk_builds b ON b.build_id=c.build_id
                     WHERE b.doc_id=(SELECT processing_doc_id FROM v5_documents
                                      WHERE document_id=:doc)
                       AND b.build_id=:build
                     ORDER BY c.seq LIMIT 1
                """), {
                    "doc": doc_a["document_id"],
                    "build": native_build["build_id"],
                })).mappings().one()

            # --- Global Retrieval Console: multi-KB document and chunk dedup ---
            console_options = (await sa.get(
                "/api/v1/v5/retrieval/console/options",
            )).json()
            assert any(
                kb["id"] == kb_public["kb_id"]
                for kb in console_options["knowledge_bases"]
            )
            profile_key = console_options["default_profile_key"]
            assert [c["strategy_id"] for c in console_options["chunkers"]] == ["cdp_native"]
            for retired in ("recursive", "token_window"):
                blocked = await sa.post("/api/v1/v5/retrieval/console/coverage", json={
                    "kb_ids": [kb_public["kb_id"]], "profile_key": profile_key, "chunker_id": retired,
                })
                assert blocked.status_code == 422, blocked.text
                assert blocked.json()["detail"]["code"] == "CHUNKER_NOT_ENABLED"
            coverage_res = await sa.post(
                "/api/v1/v5/retrieval/console/coverage",
                json={
                    "kb_ids": [kb_public["kb_id"], kb_private["kb_id"]],
                    "profile_key": profile_key,
                    "chunker_id": "cdp_native",
                },
            )
            assert coverage_res.status_code == 200, coverage_res.text
            coverage = coverage_res.json()["coverage"]
            assert coverage["authorized_document_count"] == 5
            assert coverage["missing_embedding_document_count"] == 1
            assert coverage["searchable_document_count"] == 4

            console_res = await sa.post(
                "/api/v1/v5/retrieval/console/search",
                json={
                    "kb_ids": [kb_public["kb_id"], kb_private["kb_id"]],
                    "profile_key": profile_key,
                    "chunker_id": "cdp_native",
                    "query": "shared alpha chunk",
                    "top_k": 50,
                    "top_n": 10,
                    "rerank": False,
                },
            )
            assert console_res.status_code == 200, console_res.text
            console = console_res.json()
            assert console["unique_candidate_count"] <= 50
            doc_ids = [item["document_id"] for item in console["items"]]
            assert doc_ids.count(doc_a["document_id"]) <= 1

            console_all_res = await sa.post(
                "/api/v1/v5/retrieval/console/search",
                json={
                    "kb_ids": [kb_public["kb_id"], kb_private["kb_id"]],
                    "profile_key": profile_key,
                    "chunker_id": "cdp_native",
                    "query": "shared alpha chunk",
                    "top_k": 50,
                    "top_n": 50,
                    "rerank": False,
                },
            )
            assert console_all_res.status_code == 200
            all_items = console_all_res.json()["items"]
            shared_hits = [
                item for item in all_items
                if item["document_id"] == doc_a["document_id"]
                and item["chunk_id"] == str(known_chunk["chunk_id"])
            ]
            assert len(shared_hits) == 1
            assert kb_public["name"] in shared_hits[0]["source_kbs"]
            assert kb_private["name"] in shared_hits[0]["source_kbs"]

            topk_res = await sa.post(
                "/api/v1/v5/retrieval/console/search",
                json={
                    "kb_ids": [kb_public["kb_id"], kb_private["kb_id"]],
                    "profile_key": profile_key,
                    "chunker_id": "cdp_native",
                    "query": "shared alpha chunk",
                    "top_k": 2,
                    "top_n": 1,
                    "rerank": False,
                },
            )
            assert topk_res.status_code == 200, topk_res.text
            assert len(topk_res.json()["items"]) == 1
            assert topk_res.json()["unique_candidate_count"] <= 2

            # --- ACL: public-only user and confidential document isolation ---
            async with phase5_client(
                app_factory, store, user_u.employee_id, user_u_pw,
                monkeypatch, blobs,
            ) as user_http:
                filtered = await user_http.get(f"{DOCUMENTS_API}/configurations")
                assert filtered.status_code == 200
                assert "recursive" not in {c["strategy_id"] for c in filtered.json()["chunkers"]}
                options = await user_http.get(f"{DOCUMENTS_API}/configurations?historical=true")
                assert options.status_code == 200
                assert "recursive" in {c["strategy_id"] for c in options.json()["chunkers"]}
                assert "mock:sha256:1" in {m["identity"] for m in options.json()["embeddings"]}
                assert set(options.json()) == {"chunkers", "embeddings", "vlm_models"}
                allowed = await user_http.post(
                    "/api/v1/v5/retrieval/console/search",
                    json={"kb_ids": [kb_public["kb_id"]], "profile_key": profile_key,
                          "chunker_id": "cdp_native", "query": "shared alpha chunk",
                          "top_k": 5, "top_n": 5, "rerank": False},
                )
                assert allowed.status_code == 200, allowed.text
                assert allowed.json()["items"]
                assert all(item["document_id"] != doc_f["document_id"] for item in allowed.json()["items"])
                denied = await user_http.post(
                    "/api/v1/v5/retrieval/console/search",
                    json={
                        "kb_ids": [kb_public["kb_id"], kb_private["kb_id"]],
                        "profile_key": profile_key,
                        "chunker_id": "cdp_native",
                        "query": "shared",
                        "top_k": 5,
                        "top_n": 5,
                        "rerank": False,
                    },
                )
                assert denied.status_code == 404, denied.text
                user_coverage = await user_http.post(
                    "/api/v1/v5/retrieval/console/coverage",
                    json={
                        "kb_ids": [kb_public["kb_id"]],
                        "profile_key": profile_key,
                        "chunker_id": "cdp_native",
                    },
                )
                assert user_coverage.status_code == 200, user_coverage.text
                user_counts = user_coverage.json()["coverage"]
                assert user_counts["authorized_document_count"] == 3
                assert user_counts["searchable_document_count"] == 2
                restricted = await user_http.get(
                    f"{DOCUMENTS_API}/{doc_f['document_id']}/retrieval/options",
                    params={"kb_id": kb_public["kb_id"]},
                )
                assert restricted.status_code == 404

            settings.strategies["cdp_native"].params["target_tokens"] = original
            await chunking.save(policy, chunking.Save(expected_revision=rev + 1, settings=settings), sa_emp)

            # --- Embedding Freshness + Incremental Refresh ---
            assert (await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/embedding-freshness",
                params={"kb_id": kb_public["kb_id"]},
            )).json()["status"] == "CURRENT"
            await update_mock_dimension(mig_factory, model_id, 16)
            outdated = (await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/embedding-freshness",
                params={"kb_id": kb_public["kb_id"]},
            )).json()
            assert outdated["status"] == "OUTDATED"
            assert outdated["missing_embedding_count"] == 1
            assert outdated["default_profile"]["dimension"] == 16

            refresh_res = await sa.post(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/embedding-refresh",
                params={"kb_id": kb_public["kb_id"]},
            )
            assert refresh_res.status_code == 202, refresh_res.text
            refresh_payload = refresh_res.json()
            assert refresh_payload["action"] == "embedding_refresh"
            refresh_run_id = refresh_payload["run"]["run_id"]
            assert refresh_payload["run"]["start_stage"] == "EMBEDDING"
            refresh_run = refresh_payload["run"]
            stages = {item["stage"]: item["state"] for item in refresh_run["stages"]}
            assert stages["MARKDOWN"] == "skipped"
            assert stages["VLM_CAPTION"] == "skipped"
            assert stages["CHUNK"] == "skipped"
            assert stages["EMBEDDING"] == "queued"
            assert refresh_run["refresh"]["total_builds"] == 1
            duplicate = await sa.post(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/embedding-refresh",
                params={"kb_id": kb_public["kb_id"]},
            )
            assert duplicate.status_code == 202, duplicate.text
            assert duplicate.json()["action"] == "already_running"
            assert duplicate.json()["run"]["run_id"] == refresh_run_id

            # Interrupt after the sole embedding is durable. Retrying must reuse it exactly once.
            original_execute = MockEmbeddings.execute
            state = {"calls": 0}

            async def flaky_execute(self, *args, **kwargs):
                state["calls"] += 1
                await original_execute(self, *args, **kwargs)
                raise RuntimeError("injected failure after verified embedding")

            monkeypatch.setattr(MockEmbeddings, "execute", flaky_execute)
            assert await make_worker().run_once() is False
            monkeypatch.setattr(MockEmbeddings, "execute", original_execute)

            async with mig_factory() as db:
                before_retry = int(await db.scalar(text("""
                    SELECT count(*) FROM v5_embeddings
                     WHERE doc_id=(SELECT processing_doc_id FROM v5_documents
                                    WHERE document_id=:doc)
                       AND dim=16
                """), {"doc": doc_a["document_id"]}))
            assert state["calls"] == before_retry == 1
            failed_detail = (await sa.get(f"{TASKS}/runs/{refresh_run_id}")).json()
            assert failed_detail["run"]["state"] == "failed"

            retry = await sa.post(f"{TASKS}/runs/{refresh_run_id}/retry")
            assert retry.status_code == 202, retry.text
            retry_state = {"calls": 0}

            async def counted_execute(self, *args, **kwargs):
                retry_state["calls"] += 1
                return await original_execute(self, *args, **kwargs)

            monkeypatch.setattr(MockEmbeddings, "execute", counted_execute)
            assert await make_worker().run_once() is True
            # Already verified input and projection must not trigger another embedding request.
            assert retry_state["calls"] == 0
            monkeypatch.setattr(MockEmbeddings, "execute", original_execute)

            final_detail = (await sa.get(f"{TASKS}/runs/{refresh_run_id}")).json()
            final_run = final_detail["run"]
            assert final_run["state"] == "succeeded"
            assert final_run["refresh"]["completed_builds"] == 1
            assert final_run["refresh"]["pending_builds"] == 0
            stages = {item["stage"]: item for item in final_run["stages"]}
            assert stages["EMBEDDING"]["state"] == "reused"
            assert stages["MILVUS"]["state"] in ("succeeded", "reused")
            assert stages["PUBLISHED"]["state"] == "succeeded"
            assert stages["MARKDOWN"]["state"] == "skipped"

            current = (await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/embedding-freshness",
                params={"kb_id": kb_public["kb_id"]},
            )).json()
            assert current["status"] == "CURRENT"
            assert current["covered_build_count"] == 1
            assert current["default_profile"]["dimension"] == 16

            async with mig_factory() as db:
                counts = dict((await db.execute(text("""
                    SELECT
                      (SELECT count(*) FROM v5_embeddings e
                        JOIN v5_documents d ON d.processing_doc_id=e.doc_id
                       WHERE d.document_id=:doc AND e.dim=8) AS old_dim,
                      (SELECT count(*) FROM v5_embeddings e
                        JOIN v5_documents d ON d.processing_doc_id=e.doc_id
                       WHERE d.document_id=:doc AND e.dim=16) AS new_dim
                """), {"doc": doc_a["document_id"]})).mappings().one())
            assert counts["old_dim"] == 1  # history preserved
            assert counts["new_dim"] == 1  # one per effective ChunkBuild, no duplicates

            history = (await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/history",
                params={"kb_id": kb_public["kb_id"]},
            )).json()
            kinds = {item["kind"] for item in history}
            assert {
                "embedding_refresh.started",
                "embedding.refresh.failed",
                "embedding.reused",
                "milvus.refresh.completed",
                "index.published",
                "embedding_refresh.completed",
            } <= kinds

            # Real retrieval against the new 16-dim profile works after refresh.
            new_embeddings = (await sa.get(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/retrieval/builds/"
                f"{native_build['build_id']}/embeddings",
                params={"kb_id": kb_public["kb_id"]},
            )).json()["items"]
            new_16 = next(
                item for item in new_embeddings if item["dimension"] == 16
            )
            new_search = await sa.post(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/retrieval/search",
                json={
                    "kb_id": kb_public["kb_id"],
                    "build_id": native_build["build_id"],
                    "embedding_id": new_16["embedding_id"],
                    "query": "new profile search",
                    "top_k": 10,
                    "top_n": 2,
                    "rerank": False,
                },
            )
            assert new_search.status_code == 200, new_search.text
            assert new_search.json()["embedding_profile"]["dimension"] == 16

            again = await sa.post(
                f"{DOCUMENTS_API}/{doc_a['document_id']}/embedding-refresh",
                params={"kb_id": kb_public["kb_id"]},
            )
            assert again.status_code == 202
            assert again.json()["action"] == "already_current"
    finally:
        adapter.close()
        _drop_milvus_database(uri, token, milvus_db)


class MemoryDense:
    """Keep real payload verification and scope checks, fix the two cosine scores."""

    batch_size = 128

    def __init__(self):
        self.database = f"cdp_v5_test_{uuid4().hex}"
        self.collections = {}
        self.calls = []
        self.low_score_build = None

    def ensure(self, target):
        assert target.database == self.database
        self.collections.setdefault(target.collection, {})

    def upsert(self, target, start, stop):
        from struct import Struct

        unpack = Struct(f"<{target.payload.dimension}f").unpack
        for index in range(start, stop):
            self.collections[target.collection][index] = dict(
                target.metadata(index), vector=list(unpack(target.payload.vector(index))),
            )

    def inspect(self, target):
        assert len(self.collections[target.collection]) == target.payload.count
        return int(target.scope[:12], 16) + 1

    flush = index = inspect

    def rows(self, target):
        return self.collections[target.collection].values()

    def filtered_search(self, plan, vector, top_k):
        from app.services.milvus_filter import validate_scope_row, validate_scope_vector

        self.calls.append("search")
        target = plan.target
        assert target.database == self.database
        validate_scope_vector(target, vector)
        score = 0.1 if str(target.build_id) == self.low_score_build else 0.9
        return [
            dict(pk=row["pk"], distance=score, metadata=validate_scope_row(
                target, {key: value for key, value in row.items() if key != "vector"},
            ))
            for row in list(self.rows(target))[:top_k]
        ]


@pytest.mark.skipif(
    not os.getenv("CDP_S12_TEST_DATABASE", "").startswith("cdp_v5_phase5_modes"),
    reason="Requires a fresh Phase 5.9 database separate from the Milvus suite",
)
@integration
async def test_phase59_retrieval_modes(app_factory, mig_factory, store, monkeypatch):
    from types import SimpleNamespace

    from app.services import lexical_index, retrieval_configuration, retrieval_execution
    from app.services.dynamic_configuration import DynamicConfiguration
    from app.services.retrieval_runtime import ManagedQueryEmbedding

    adapter = MemoryDense()
    monkeypatch.setenv("CDP_V5_DENSE_DATABASE", adapter.database)
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    blobs = DocumentBlobStore(
        store.root, minio_client=FakeMinio(), bucket="phase5-originals",
        artifact_bucket="phase5-artifacts",
    )
    worker = DocumentUpdateCoordinator(
        mig_factory, store, blobs, adapter=adapter,
        embeddings=[mock_embedding(dimension=8, metric="cosine")],
    )
    await seed_mock_profile(mig_factory)
    super_id, employee, secret = await ensure_super_admin(app_factory)
    reader, reader_secret = await create_account(app_factory, super_id, "p59-reader")

    @asynccontextmanager
    async def open_adapter():
        adapter.calls.append("open")
        yield adapter

    async def embed(self, config, query):
        adapter.calls.append("embed")
        assert config.provider == "cdp.local.mock"
        return await original_embed(self, config, query)

    async def unexpected_rerank(*args, **kwargs):
        pytest.fail("A search with rerank=False attempted reranking")

    original_embed = ManagedQueryEmbedding.embed
    monkeypatch.setattr(ManagedQueryEmbedding, "embed", embed)
    monkeypatch.setattr(retrieval_execution, "execute_rerank", unexpected_rerank)
    monkeypatch.setattr(retrieval_api, "open_milvus_adapter", open_adapter)
    console = "/api/v1/v5/retrieval/console"
    async with phase5_client(app_factory, store, employee, secret, monkeypatch, blobs) as sa:
        public = (await create_kb(sa, "Modes public", "public", False))["kb_id"]
        private = (await create_kb(sa, "Modes private", "private", False))["kb_id"]
        first, _ = await upload_and_process(
            sa, worker, mig_factory, "first.md", "# Alpha\n\nMaxSim coverage.", [public],
        )
        second, _ = await upload_and_process(
            sa, worker, mig_factory, "second.md", "# Beta\n\nSomething else.", [public],
        )
        document = f"{DOCUMENTS_API}/{first['document_id']}/retrieval"
        options = await sa.get(f"{document}/options", params={"kb_id": public})
        assert options.status_code == 200, options.text
        build = next(item for item in options.json()["builds"] if item["is_effective"])
        adapter.low_score_build = build["build_id"]
        embeddings = await sa.get(
            f"{document}/builds/{build['build_id']}/embeddings", params={"kb_id": public},
        )
        assert embeddings.status_code == 200, embeddings.text
        single = dict(kb_id=public, build_id=build["build_id"],
                      embedding_id=embeddings.json()["items"][0]["embedding_id"])
        choices = await sa.get(f"{console}/options")
        assert choices.status_code == 200, choices.text
        modes = {"dense", "lexical", "hybrid"}
        assert set(options.json()["modes"]) == set(choices.json()["modes"]) == modes
        scope = dict(kb_ids=[public], profile_key=choices.json()["default_profile_key"],
                     chunker_id=build["strategy_id"])
        params = dict(query="MaxSim", top_k=2, dense_top_k=2, lexical_top_k=2,
                      fusion_top_k=2, top_n=2, rrf_k=20, rerank=False)
        lexical = await sa.post(f"{console}/search", json={**params, **scope, "mode": "lexical"})
        assert lexical.status_code == 200, lexical.text
        assert adapter.calls == []
        assert [item["document_id"] for item in lexical.json()["items"]] == [first["document_id"]]
        hit, = lexical.json()["items"]
        assert lexical.json()["actual_mode"] == "lexical"
        assert hit["source_kb_ids"] == [public]
        assert hit["source_version_id"] == first["source_version_id"]
        assert hit["dense_rank"] is hit["vector_score"] is hit["rrf_rank"] is None
        assert hit["lexical_rank"] == 1 and hit["lexical_score"] > 0
        assert hit["lexical_projection_id"]
        empty = await sa.post(f"{document}/search", json={
            **params, **single, "mode": "lexical", "query": "unseenword",
        })
        assert empty.status_code == 200, empty.text
        assert empty.json()["insufficient_evidence"] is True
        assert empty.json()["items"] == []
        assert adapter.calls == []

        dense = await sa.post(f"{console}/search", json={**params, **scope, "mode": "dense"})
        assert dense.status_code == 200, dense.text
        assert dense.json()["actual_mode"] == "dense"
        assert [row["document_id"] for row in dense.json()["items"]] == [
            second["document_id"], first["document_id"],
        ]
        assert adapter.calls.count("embed") == 1
        assert adapter.calls.count("search") == 2

        # A second-place dense hit overtakes first place via its BM25 rank.
        hybrid = await sa.post(f"{console}/search", json={**params, **scope, "mode": "hybrid"})
        assert hybrid.status_code == 200, hybrid.text
        result = hybrid.json()
        assert result["actual_mode"] == "hybrid" and result["degraded_reason"] is None
        assert result["insufficient_evidence"] is False
        winner, other = result["items"]
        assert winner["chunk_id"] == hit["chunk_id"]
        assert (winner["dense_rank"], winner["lexical_rank"], winner["rrf_rank"]) == (2, 1, 1)
        assert winner["rrf_score"] == pytest.approx(1 / 22 + 1 / 21)
        assert other["document_id"] == second["document_id"]
        assert (other["dense_rank"], other["lexical_rank"], other["rrf_rank"]) == (1, None, 2)
        assert other["rrf_score"] == pytest.approx(1 / 21)
        diagnostics = result["diagnostics"]
        assert diagnostics["before_limit"] == diagnostics["after_limit"] == 2
        assert diagnostics["duplicates"] == 1
        assert diagnostics["dense_pool"] == [[other["build_id"], other["seq"]],
                                             [winner["build_id"], winner["seq"]]]
        assert not diagnostics["dense_pool_truncated"]
        assert {"embedding", "lexical", "fusion"} <= diagnostics["timings_ms"].keys()

        async with phase5_client(
            app_factory, store, reader.employee_id, reader_secret, monkeypatch, blobs,
        ) as user:
            adapter.calls.clear()
            for mode in sorted(modes):
                denied = await user.post(f"{console}/search", json={
                    **params, **scope, "mode": mode, "kb_ids": [public, private],
                })
                assert denied.status_code == 404, denied.text
            assert "embed" not in adapter.calls and "search" not in adapter.calls
            allowed = await user.post(f"{document}/search", json={
                **params, **single, "mode": "lexical",
            })
            assert allowed.status_code == 200, allowed.text
            assert allowed.json()["items"][0]["chunk_id"] == hit["chunk_id"]

            # Legacy KB-level search denials override public visibility, including
            # selections made before the denial. Revoke before testing document ACLs.
            grant = uuid4()
            before = await user.get(f"{console}/options")
            assert public in {kb["id"] for kb in before.json()["knowledge_bases"]}
            async with app_factory.begin() as db:
                await db.execute(text("""
                    INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
                    VALUES (:grant,:reader,:kb,'search','deny')
                """), {"grant": grant, "reader": reader.user_id, "kb": public})
            adapter.calls.clear()
            after = await user.get(f"{console}/options")
            assert after.status_code == 200, after.text
            assert public not in {kb["id"] for kb in after.json()["knowledge_bases"]}
            for suffix in ("options", f"builds/{build['build_id']}/embeddings"):
                denied = await user.get(f"{document}/{suffix}", params={"kb_id": public})
                assert denied.status_code == 404, denied.text
            coverage = await user.post(f"{console}/coverage", json=scope)
            assert coverage.status_code == 404, coverage.text
            for endpoint, selection in ((document, single), (console, scope)):
                for mode in sorted(modes):
                    denied = await user.post(f"{endpoint}/search", json={
                        **params, **selection, "mode": mode,
                    })
                    assert denied.status_code == 404, denied.text
            assert "embed" not in adapter.calls and "search" not in adapter.calls
            async with app_factory.begin() as db:
                await db.execute(text("""
                    UPDATE resource_grants SET revoked_at=clock_timestamp(), rev=rev+1
                    WHERE grant_id=:grant
                """), {"grant": grant})
            restored = await user.get(f"{document}/options", params={"kb_id": public})
            assert restored.status_code == 200, restored.text

            # A search-only denial takes effect on this session and these same IDs.
            async with app_factory.begin() as db:
                await db.execute(text("""
                    INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
                    SELECT :grant,:reader,processing_doc_id,'search','deny'
                      FROM v5_documents WHERE document_id=:document
                """), {"grant": uuid4(), "reader": reader.user_id, "document": first["document_id"]})
            adapter.calls.clear()
            for mode in sorted(modes):
                denied = await user.post(f"{document}/search", json={
                    **params, **single, "mode": mode,
                })
                assert denied.status_code == 404, denied.text
            assert "embed" not in adapter.calls and "search" not in adapter.calls
            for mode in sorted(modes):
                filtered = await user.post(f"{console}/search", json={
                    **params, **scope, "mode": mode,
                })
                assert filtered.status_code == 200, filtered.text
                assert "dense_pool" not in filtered.json()["diagnostics"]
                expected = [] if mode == "lexical" else [second["document_id"]]
                assert [row["document_id"] for row in filtered.json()["items"]] == expected

        async with mig_factory.begin() as db:
            doc_id = await db.scalar(text(
                "SELECT doc_id FROM v5_chunk_builds WHERE build_id=:build"
            ), {"build": build["build_id"]})
            from app.services.retrieval_text import BUDGET
            projection = await lexical_index.publish(db, doc_id, build["build_id"], enabled=False, projection=BUDGET)
            assert str(projection) == hit["lexical_projection_id"]
        adapter.calls.clear()
        unavailable = await sa.post(f"{document}/search", json={
            **params, **single, "mode": "lexical",
        })
        assert unavailable.status_code == 409, unavailable.text
        assert unavailable.json()["detail"]["code"] == "LEXICAL_NOT_PUBLISHED"
        assert adapter.calls == []
        fallback = await sa.post(f"{document}/search", json={
            **params, **single, "mode": "hybrid",
        })
        assert fallback.status_code == 200, fallback.text
        assert fallback.json()["actual_mode"] == "dense"
        assert fallback.json()["degraded_reason"] == "LEXICAL_NOT_PUBLISHED"
        assert fallback.json()["items"][0]["chunk_id"] == hit["chunk_id"]
        assert fallback.json()["items"][0]["rrf_score"] is None

        # A settings revision must govern both endpoints, even on fallback.
        service = DynamicConfiguration(SimpleNamespace(engine=app_factory.kw["bind"]), None)
        settings = retrieval_configuration.defaults()
        settings.modes = ["hybrid", "lexical"]
        settings.default_mode = "hybrid"
        await retrieval_configuration.save(
            service, retrieval_configuration.Save(expected_revision=0, settings=settings), employee,
        )
        adapter.calls.clear()
        for endpoint, selection in ((document, single), (console, scope)):
            refreshed = await sa.get(
                f"{endpoint}/options", params={"kb_id": public} if endpoint == document else {},
            )
            assert refreshed.status_code == 200, refreshed.text
            assert refreshed.json()["modes"] == settings.modes
            assert refreshed.json()["defaults"]["default_mode"] == "hybrid"
            disabled = await sa.post(f"{endpoint}/search", json={
                **params, **selection, "mode": "dense",
            })
            assert disabled.status_code == 403, disabled.text
            assert disabled.json()["detail"]["code"] == "RETRIEVAL_MODE_DISABLED"
        assert adapter.calls == []
        for endpoint, selection in ((document, single), (console, scope)):
            no_fallback = await sa.post(f"{endpoint}/search", json={**params, **selection})
            assert no_fallback.status_code == 409, no_fallback.text
            assert no_fallback.json()["detail"]["code"] == "LEXICAL_NOT_PUBLISHED"

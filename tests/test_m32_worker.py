"""Opt-in, synthetic, disposable PG17 only. No storage or inference clients."""
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from app.db import bootstrap_postgres as pg, bootstrap_v5 as v5
from app.db.bootstrap_store import BootstrapError, BootstrapStore, Candidate
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.dynamic_configuration import DynamicConfiguration
from scripts import p3_run_worker as cli


def test_no_migration_fallback(tmp_path, monkeypatch):
    store = BootstrapStore(tmp_path)
    with pytest.raises(BootstrapError, match="WORKER_CREDENTIAL_REQUIRED"):
        store.worker_candidate()
    app = Candidate(host="127.0.0.1", port=25432, database="cdp_v5_dev",
                    username="cdp_v5_app", password=uuid4().hex)
    monkeypatch.setattr(store, "load", lambda: (app.target, app.password))
    def secret(path, _limit):
        assert str(path).replace(chr(92), "/") == "/run/secrets/cdp_v5_worker_password"
        return b""

    monkeypatch.setattr("app.db.bootstrap_store._read", secret)
    with pytest.raises(BootstrapError, match="WORKER_CREDENTIAL_REQUIRED"):
        store.worker_candidate()
    monkeypatch.setattr("app.db.bootstrap_store._read", lambda *_: uuid4().hex.encode())
    candidate = store.worker_candidate()
    assert candidate.username == "cdp_v5_worker"
    assert candidate.database == app.database and candidate.host == app.host


@pytest.mark.asyncio
async def test_isolated_worker(monkeypatch, tmp_path):
    host = os.getenv("M32_TEST_HOST", "")
    if not host.startswith("cdp-m32a-") or not host.endswith("-pg"):
        pytest.skip("dedicated disposable M3.2-A network required")
    from pathlib import Path
    from sqlalchemy.engine import URL

    def password(role):
        return Path("/tmp", role).read_text().strip()

    def engine(role):
        return create_async_engine(URL.create("postgresql+asyncpg", host=host,
            database=v5.VALIDATION_DB, username="cdp_v5_" + role, password=password(role)),
            hide_parameters=True)

    owner, app = engine("migrator"), engine("app")
    actor, service, obj, content, kb, doc, document, source, entry, job = [uuid4() for _ in range(10)]
    params = dict(u=actor, s=service, o=obj, c=content, k=kb, d=doc, v=document, sv=source,
                  e=entry, j=job, h=bytes(32))
    async with owner.begin() as c:
        assert (await pg.inspect_connection(c, migration=True, validation=True)).state == "DATABASE_READY"
        assert not await c.scalar(text("SELECT EXISTS(SELECT FROM v5_document_update_jobs)"))
        for sql in (
            "INSERT INTO principals(principal_id,issuer,subject,kind,status) VALUES (:u,'local','actor','user','active'),(:s,'internal','mineru-test','service','active')",
            "INSERT INTO user_accounts(user_id,name,role,status) VALUES (:u,'synthetic','SUPER_ADMIN','ACTIVE')",
            "INSERT INTO stored_objects(object_id,generation,backend,object_key,object_version,checksum,size,state) VALUES (:o,nextval('storage_generation'),'local','test','1',:h,0,'live')",
            "INSERT INTO contents(content_id,domain,sha256,size,object_id,generation,state) VALUES (:c,'test',:h,0,:o,1,'verified')",
            "INSERT INTO v5_knowledge_bases(kb_id,owner_id,slug,state,settings) VALUES (:k,:u,'test','active','{}')",
            "INSERT INTO kb_documents(kb_document_id,kb_id,content_id,creator_id,name,state,metadata) VALUES (:d,:k,:c,:u,'test','active','{}')",
            "INSERT INTO v5_documents(document_id,processing_doc_id,owner_id,name,extension,mime_type,size_bytes,sha256,latest_source_revision,confidential) VALUES (:v,:d,:u,'test.md','md','text/markdown',0,:h,1,false)",
            "INSERT INTO v5_document_source_versions(source_version_id,document_id,revision,content_id,filename,extension,mime_type,size_bytes,sha256,created_by,processing_doc_id,target_stage) VALUES (:sv,:v,1,:c,'test.md','md','text/markdown',0,:h,:u,:d,'MARKDOWN')",
            "INSERT INTO v5_document_processing_entries(entry_id,document_id,kind,request_key,state,requested_by) VALUES (:e,:v,'start','test','queued',:u)",
            "INSERT INTO v5_document_update_jobs(job_id,document_id,entry_id,source_version_id,dispatch_key,state,requested_by) VALUES (:j,:v,:e,:sv,'test','queued',:u)",
            "INSERT INTO v5_document_run_stages(stage_row_id,job_id,document_id,source_version_id,stage,state) VALUES (gen_random_uuid(),:j,:v,:sv,'MARKDOWN','queued')",
            """INSERT INTO dynamic_configuration(config_id,namespace,schema_version,revision,config,updated_by)
               VALUES ('provider.siliconflow','provider',2,1,
               '{"endpoint": "https://api.siliconflow.cn/v1","timeout_seconds": 90,"enabled": true}','test')""",
        ):
            await c.execute(text(sql), params)

    candidate = Candidate(host=host, port=5432, database=v5.VALIDATION_DB,
                          username="cdp_v5_worker", password=password("worker"), ssl_mode="disable")
    monkeypatch.setenv("CDP_SETUP_DATABASE_TARGETS", host + ":5432")
    monkeypatch.setenv("CDP_SETUP_DATABASE_NETWORKS", "172.16.0.0/12,192.168.0.0/16,10.0.0.0/8")
    monkeypatch.setattr(cli, "bootstrap_store", lambda: SimpleNamespace(worker_candidate=lambda: candidate, managed=True))
    pool, factory = await cli._worker_factory()
    async with app.connect() as c:
        assert (await pg.inspect_connection(c, validation=True)).state == "DATABASE_READY"
        assert not await c.scalar(text("SELECT has_table_privilege('v5_embeddings','INSERT')"))
    settings = DynamicConfiguration(SimpleNamespace(engine=app), None)
    assert (await settings.read("provider.siliconflow"))["revision"] == 1
    from unittest.mock import AsyncMock
    from app.services.asset_storage import LocalOriginals
    from app.services.parse_bundle import LIMIT
    blobs = SimpleNamespace(read_bytes_async=AsyncMock(return_value=b"synthetic"))
    worker = DocumentUpdateCoordinator(factory, LocalOriginals(tmp_path, LIMIT), blobs, adapter=None)
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    runtime = cli.V5DocumentWorker(factory, worker.originals, None, document_updates=worker, p3_enabled=False)
    assert await worker._check_actor_process_permission(actor, document)
    assert not await worker._check_actor_process_permission(uuid4(), document)
    async with factory.begin() as db:
        assert (await worker._internal_service(db))[0] == service
        assert await db.scalar(text("SELECT current_user")) == "cdp_v5_worker"
        await db.execute(text("SELECT * FROM v5_document_update_jobs FOR UPDATE"))
        assert await runtime.run_once() is False
    current = dict(await worker._claim(service))
    token = current["lease_token"]
    await worker._ensure_stages_initialized(current)
    # Synthetic database fixture. No PDF parser, object store, provider or index.
    md = await worker._materialize_markdown(document, source, actor_id=actor)
    assert md.markdown_id

    await worker._heartbeat(job, token)
    assert await worker._claim(service) is None
    error = RuntimeError("synthetic")
    for i in (1, 2):
        attempt = await worker._begin_stage_attempt(current, "MARKDOWN", service_id=service, token=token)
        assert attempt[2] == i
        await worker._fail_stage_attempt(current, "MARKDOWN", *attempt, error)
    await worker._finish_failed(current, token, error)
    async with factory.begin() as db:
        assert await db.scalar(text("SELECT count(*) FROM v5_document_run_attempts WHERE state='failed'")) == 2
        assert await db.scalar(text("SELECT state FROM v5_document_update_jobs")) == "failed"
        for table in ("v5_artifacts v5_document_markdown_versions v5_chunk_builds v5_chunks "
                      "v5_embeddings v5_dense_index_versions v5_index_current_versions").split():
            await db.execute(text(f"INSERT INTO {table} SELECT * FROM {table} WHERE false"))
        for sql in ("CREATE TABLE forbidden(i int)", "CREATE ROLE forbidden",
                    "SET ROLE cdp_v5_migrator", "SET ROLE cdp_v5_app",
                    "UPDATE principals SET principal_id=principal_id",
                    "UPDATE user_accounts SET role=role", "DELETE FROM v5_documents",
                    "SELECT * FROM dynamic_credentials", "UPDATE dynamic_configuration SET revision=2",
                    "UPDATE alembic_version SET version_num='other'"):
            with pytest.raises(DBAPIError) as denied:
                async with db.begin_nested():
                    await db.execute(text(sql))
            assert denied.value.orig.sqlstate == "42501"
    async with owner.begin() as c:
        await c.execute(text("UPDATE v5_document_update_jobs SET state='queued' WHERE job_id=:j"), params)
    retry = dict(await worker._claim(service))
    assert retry["attempt_count"] == 2
    last = await worker._begin_stage_attempt(retry, "MARKDOWN", service_id=service, token=retry["lease_token"])
    await worker._complete_stage_attempt(retry, "MARKDOWN", *last, reused=False, artifact_ids=[str(md.markdown_id)])
    await worker._finish_success(retry, retry["lease_token"])
    async with factory.begin() as db:
        assert await db.scalar(text("SELECT state FROM v5_document_update_jobs")) == "succeeded"
    assert await runtime.run_once() is False
    # Exercise the real startup/idle/disposal path only after all synthetic jobs are closed.
    monkeypatch.setenv("CDP_DATABASE_BOOTSTRAP", "1")
    args = SimpleNamespace(worker_id="m32-isolated", once=True, lease_seconds=60)
    assert await cli._run_v5_document_worker(
        args, SimpleNamespace(DATA_DIR=tmp_path), "0" * 64, "2026-12-18T00:00:00+00:00",
    ) == 0
    async with owner.connect() as db:
        await db.execute(text("GRANT DELETE ON v5_documents TO cdp_v5_worker"))
        assert (await pg.inspect_connection(db, migration=True, validation=True)).state == "DATABASE_INCOMPATIBLE"
        await db.rollback()
    for e in (pool, app, owner):
        await e.dispose()

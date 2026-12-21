"""Embedding lifecycle tests for the disposable PostgreSQL fixture."""
import asyncio
from hashlib import sha256
import os
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from uuid import UUID, uuid4

from sqlalchemy import text

from app.core.config import get_settings
from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.services.embedding_rebuilds import configure_embedding, embedding_rebuild_once, embedding_state, submit_rebuild
from app.services.kb_embedding import write_binding
from app.services.library_document_service import attach_document, detach_document
from app.services.model_registry import select_model
from app.services.p5_vector_index import stable_index_id
from app.services.p5_vector_search import load_chunk_texts, load_scope
from app.services.vector_index_jobs import (
    collection_for_snapshot, index_job_once, legacy_model, submit_job, write_index,
)


LEGACY_KB = UUID("f33060e2-450e-4619-9443-f3dc4ed7da02")


def fixture_db():
    config = DatabaseSettings()
    if (config.DATABASE_HOST, config.DATABASE_PASSWORD.get_secret_value()) != (
            "127.0.0.1", "cdp-isolated-fixture") or config.DATABASE_PORT == 5432:
        raise RuntimeError("Use the isolated fixture database")
    return DatabaseManager(config)


async def seed_index(conn, kb, snapshot, *, legacy=False):
    source, doc, run, artifact, build, chunk = (uuid4() for _ in range(6))
    body = "A document used to verify Embedding migration."
    digest = sha256(body.encode()).hexdigest()
    index_id = stable_index_id(kb, source)
    params = dict(kb=kb, source=source, doc=doc, run=run, artifact=artifact, build=build, chunk=chunk,
                  body=body, digest=digest, source_hash=source.hex * 2, chars=len(body), index_id=index_id,
                  collection=collection_for_snapshot(snapshot), model=snapshot["model"], dim=snapshot["dimension"])
    statements = (
        "INSERT INTO source_files (id, sha256, size_bytes) VALUES (:source, :source_hash, 8)",
        "INSERT INTO documents (id,source_file_id) VALUES (:doc,:source)",
        "INSERT INTO knowledge_base_documents (kb_id,document_id) VALUES (:kb,:doc)",
        """INSERT INTO processing_runs (id,document_id,processing_fingerprint,pipeline_version,status)
           VALUES (:run,:doc,'fixture','test','completed')""",
        """INSERT INTO document_artifacts (id,document_id,processing_run_id,artifact_type,bucket,object_key,
                   sha256,size_bytes,status,verified_at)
           VALUES (:artifact,:doc,:run,'final_markdown','fixture',:source_hash,:digest,8,'available',now())""",
        """INSERT INTO chunk_builds (id,document_id,processing_run_id,source_artifact_id,markdown_sha256,
                   chunker_version,config_sha256,config_json,status,chunk_count)
           VALUES (:build,:doc,:run,:artifact,:digest,'fixture',:digest,'{}','completed',1)""",
        """INSERT INTO document_chunks (id,chunk_build_id,chunk_index,chunk_text,content_sha256,heading_path,
                   block_kinds,source_start_line,source_end_line,is_oversized,char_count)
           VALUES (:chunk,:build,0,:body,:digest,'[]','["paragraph"]',1,1,false,:chars)""",
    )
    for statement in statements:
        await conn.execute(text(statement), params)
    if legacy:
        await conn.execute(text("""
            INSERT INTO knowledge_base_vector_indexes (id,knowledge_base_id,source_file_id,document_id,
                chunk_build_id,collection_name,embedding_model,embedding_dim,chunk_count,status)
            VALUES (:index_id,:kb,:source,:doc,:build,:collection,:model,:dim,1,'ready')
        """), params)
    else:
        plan = dict(source_file_id=str(source), document_id=str(doc), collection_name=params["collection"],
                    embedding_model=snapshot["model"], embedding_dim=snapshot["dimension"], chunk_count_requested=1)
        await write_index(conn, kb, plan, build, index_id, index_id, snapshot)
    return params


async def seed_legacy():
    db = fixture_db()
    try:
        async with db.engine.begin() as conn:
            await conn.execute(text("INSERT INTO knowledge_bases (id,name) VALUES (:kb,'Legacy fixture')"),
                               {"kb": LEGACY_KB})
            await seed_index(conn, LEGACY_KB, legacy_model(get_settings()).snapshot(), legacy=True)
    finally:
        await db.dispose()


@skipUnless(os.getenv("CDP_TEST_EMBEDDING_DATABASE") == "1", "Use the disposable Embedding database")
class EmbeddingLifecycle(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = fixture_db()
        self.settings = get_settings()
        self.local = legacy_model(self.settings).snapshot()
        self.target = select_model(self.settings, "embedding", "local", "bge-m3").snapshot()
        self.kb = uuid4()
        async with self.db.engine.begin() as conn:
            await conn.execute(text("INSERT INTO knowledge_bases (id,name) VALUES (:kb,'Embedding fixture')"),
                               {"kb": self.kb})
            await write_binding(conn, self.kb, self.local)
            self.first = await seed_index(conn, self.kb, self.local)

    async def asyncTearDown(self):
        await self.db.dispose()

    async def test_migration_backfills_legacy_configuration_and_preserves_scope(self):
        scope = await load_scope(self.db, LEGACY_KB)
        record, = scope["indexes"]
        self.assertEqual(stable_index_id(LEGACY_KB, record["source_file_id"]), record["index_id"])
        state = await embedding_state(self.db, LEGACY_KB)
        self.assertEqual((self.local["fingerprint"], 1),
                         (state["binding"]["fingerprint"], state["indexed_documents"]))

    async def test_binding_survives_detach_and_a_stale_index_can_be_replaced(self):
        async with self.db.session_factory() as session:
            await detach_document(session, self.kb, self.first["doc"])
        self.assertEqual((await embedding_state(self.db, self.kb))["binding"]["fingerprint"],
                         self.local["fingerprint"])
        await configure_embedding(self.db, self.kb, self.target)
        async with self.db.session_factory() as session:
            await attach_document(session, self.kb, self.first["doc"])
        self.assertEqual((await load_scope(self.db, self.kb))["index_count"], 0)
        with self.assertRaisesRegex(ValueError, "KB_EMBEDDING_MISMATCH"):
            await submit_job(self.db, self.settings, kb_id=self.kb, run_id=self.first["run"],
                             snapshot=self.local, replaces_scope_id=None)
        queued = await submit_job(self.db, self.settings, kb_id=self.kb, run_id=self.first["run"],
                                  snapshot=self.target, replaces_scope_id=None)
        self.assertEqual("QUEUED", queued["result"])
        with patch("app.services.vector_index_jobs.build_chunks_for_run",
                   return_value={"chunk_build_id": str(self.first["build"])}), patch(
                       "app.services.p5_vector_index.publish_vectors"):
            self.assertTrue(await index_job_once(self.db, self.settings))
        scope = await load_scope(self.db, self.kb)
        self.assertEqual((1, self.target["fingerprint"]),
                         (scope["index_count"], scope["model_config"]["fingerprint"]))

    async def test_rebuild_failure_then_atomic_success(self):
        async with self.db.engine.begin() as conn:
            await seed_index(conn, self.kb, self.local)
        original = await load_scope(self.db, self.kb)
        with self.assertRaisesRegex(ValueError, "KB_EMBEDDING_REBUILD_REQUIRED"):
            await configure_embedding(self.db, self.kb, self.target)
        failed_job = await submit_rebuild(self.db, self.kb, self.target)
        self.assertEqual(failed_job["id"], (await submit_rebuild(self.db, self.kb, self.target))["id"])
        with self.assertRaisesRegex(ValueError, "KB_EMBEDDING_REBUILD_IN_PROGRESS"):
            await submit_job(self.db, self.settings, kb_id=self.kb, run_id=self.first["run"],
                             snapshot=self.local, replaces_scope_id=None)
        loop = asyncio.get_running_loop()

        async def still_original():
            live = await load_scope(self.db, self.kb)
            self.assertEqual(self.local["fingerprint"], live["model_config"]["fingerprint"])
            self.assertEqual([row["index_id"] for row in original["indexes"]],
                             [row["index_id"] for row in live["indexes"]])

        calls = []

        def publish(plan, *, progress, **kwargs):
            asyncio.run_coroutine_threadsafe(still_original(), loop).result(timeout=15)
            calls.append(plan["index_id"])
            progress(plan["chunk_count_requested"])
            if len(calls) == 2:
                raise ValueError("FIXTURE_SECOND_DOCUMENT_FAILED")

        with patch("app.services.p5_vector_index.publish_vectors", side_effect=publish):
            self.assertTrue(await embedding_rebuild_once(self.db, self.settings))
            state = await embedding_state(self.db, self.kb)
            self.assertEqual("failed", state["rebuild"]["status"])
            await still_original()
            next_job = await submit_rebuild(self.db, self.kb, self.target)
            self.assertNotEqual(failed_job["id"], next_job["id"])
            self.assertTrue(await embedding_rebuild_once(self.db, self.settings))

        state = await embedding_state(self.db, self.kb)
        current = await load_scope(self.db, self.kb)
        self.assertEqual(("completed", 2, self.target["fingerprint"]),
                         (state["rebuild"]["status"], current["index_count"], current["model_config"]["fingerprint"]))
        self.assertEqual(set(calls[2:]), {str(row["index_id"]) for row in current["indexes"]})
        captured = next(row for row in original["indexes"] if row["document_id"] == self.first["doc"])
        hit = dict(index_id=str(captured["index_id"]), chunk_id=str(self.first["chunk"]), chunk_index=0,
                   content_sha256=self.first["digest"], score=.8, vector_id="fixture")
        result, = await load_chunk_texts(self.db, self.kb, [hit], indexes=original["indexes"])
        self.assertEqual(self.first["body"], result["text"])

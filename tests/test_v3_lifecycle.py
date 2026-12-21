"""Lifecycle invariants with disposable PostgreSQL and bounded storage probes."""
from datetime import datetime, timezone
import os
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from uuid import uuid4

from minio.error import S3Error
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert

from app.core.config import Settings
from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import Document, DocumentArtifact, KnowledgeBase, KnowledgeBaseDocument, ProcessingRun, SourceFile
from app.models.chunks import ChunkBuild
from app.services.document_lifecycle import deletion_plan
from app.services.kb_embedding import write_binding
from app.services.knowledge_base_service import delete_knowledge_base
from app.services.library_document_service import attach_document, detach_document
from app.services.model_registry import select_model
from app.services.p5_vector_index import stable_index_id
from app.services.p5_vector_search import load_scope
from app.services.storage_audit import storage_audit
from app.services.vector_index_jobs import collection_for_snapshot, get_job, publish_index, write_index


@skipUnless(os.getenv("KB_V3_DB_TEST") == "1", "requires disposable PostgreSQL")
class LifecycleIntegration(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.settings = Settings(_env_file=None)
        self.db = DatabaseManager(DatabaseSettings(_env_file=None))
        self.addAsyncCleanup(self.db.dispose)
        self.a, self.b, self.source, self.doc, self.run, self.artifact, self.build = (uuid4() for _ in range(7))
        self.job = uuid4()
        self.config = select_model(self.settings, "embedding", "local", self.settings.EMBEDDING_MODEL).snapshot()
        self.plan = {"source_file_id": str(self.source), "document_id": str(self.doc),
                     "collection_name": collection_for_snapshot(self.config), "embedding_model": self.config["model"],
                     "embedding_dim": self.config["dimension"], "chunk_count_requested": 1}
        async with self.db.session_factory.begin() as session:
            session.add(SourceFile(id=self.source, sha256=(str(self.source.hex) * 2), size_bytes=10))
            session.add_all(KnowledgeBase(id=kb, name=str(kb)) for kb in (self.a, self.b))
            await session.flush()
            session.add(Document(id=self.doc, source_file_id=self.source))
            await session.flush()
            session.add_all(KnowledgeBaseDocument(kb_id=kb, document_id=self.doc) for kb in (self.a, self.b))
            session.add(ProcessingRun(id=self.run, document_id=self.doc, status="completed", pipeline_version="fixture",
                                      processing_fingerprint="test"))
            await session.flush()
            session.add(DocumentArtifact(id=self.artifact, document_id=self.doc, processing_run_id=self.run,
                        artifact_type="final_markdown", bucket="cdp-artifacts", object_key="fixture-" + str(self.artifact),
                        sha256="b"*64, size_bytes=20, status="available", verified_at=datetime.now(timezone.utc)))
            await session.flush()
            await session.execute(insert(ChunkBuild).values(id=self.build, document_id=self.doc, processing_run_id=self.run,
                        source_artifact_id=self.artifact, markdown_sha256="b"*64, chunker_version="fixture",
                        config_sha256="c"*64, config_json={}, status="completed", chunk_count=1))
        async with self.db.engine.begin() as conn:
            for kb in (self.a, self.b):
                await write_binding(conn, kb, self.config)
                await write_index(conn, kb, self.plan, self.build, stable_index_id(kb, self.source), kb, self.config)
            result = await conn.execute(text("""
                INSERT INTO vector_index_jobs (id,kb_id,source_file_id,run_id,config,status,phase)
                SELECT :id,:kb,:source,:run,config,'running','embedding'
                FROM knowledge_base_embedding_configs WHERE kb_id=:kb
            """), {"id": self.job, "kb": self.a, "source": self.source, "run": self.run})
            self.assertEqual(result.rowcount, 1)

    async def test_detach_fences_staging_and_preserves_other_library(self):
        async with self.db.engine.connect() as conn:
            before = await deletion_plan(conn, self.doc)
        self.assertEqual((before["memberships"], before["active_index_jobs"]), (2, 1))
        self.assertEqual((await load_scope(self.db, self.a))["index_count"], 1)
        async with self.db.session_factory() as session:
            self.assertTrue(await detach_document(session, self.a, self.doc))
            self.assertFalse(await detach_document(session, self.a, self.doc))
        self.assertEqual((await get_job(self.db, self.job))["phase"], "cancelled")
        self.assertEqual((await load_scope(self.db, self.a))["index_count"], 0)
        self.assertEqual((await load_scope(self.db, self.b))["index_count"], 1)
        async with self.db.session_factory() as session:
            self.assertTrue(await attach_document(session, self.a, self.doc))
        self.assertEqual((await load_scope(self.db, self.a))["index_count"], 0)
        with self.assertRaisesRegex(ValueError, "INDEX_JOB_NO_LONGER_RUNNING"):
            async with self.db.engine.begin() as conn:
                await publish_index(conn, {"id": self.job, "kb_id": self.a}, self.plan, self.build,
                                    stable_index_id(self.a, self.source))
        async with self.db.session_factory() as session:
            kb = await session.get(KnowledgeBase, self.a, with_for_update=True)
            await delete_knowledge_base(session, kb)
            self.assertIsNone(await session.get(KnowledgeBase, self.a))
            self.assertIsNotNone(await session.get(SourceFile, self.source))
            self.assertIsNotNone(await session.get(DocumentArtifact, self.artifact))
        with self.assertRaisesRegex(ValueError, "P5_SEARCH_KB_NOT_ACTIVE_OR_MISSING"):
            await load_scope(self.db, self.a)
        self.assertEqual((await load_scope(self.db, self.b))["index_count"], 1)

    async def test_audit_checks_missing_objects_and_unpublished_vector_scope(self):
        class MissingKey(S3Error):
            def __init__(self):
                Exception.__init__(self, "fixture object is missing")

            @property
            def code(self):
                return "NoSuchKey"

        class MinioFixture:
            def stat_object(self, *args):
                raise MissingKey()
            def list_objects(self, *args, **kwargs):
                return iter([SimpleNamespace(object_name="unreferenced-check")])

        collection = self.plan["collection_name"]
        kb_id = self.a
        orphan = uuid4()
        class MilvusFixture:
            def list_collections(self, **kwargs):
                return [collection]
            def query(self, name, **kwargs):
                if kwargs["output_fields"] == ["count(*)"]:
                    return [{"count(*)": 0}]
                return [{"kb_id": str(kb_id), "index_id": str(orphan)}]

        with (patch("app.services.storage_audit.make_minio_client", return_value=MinioFixture()),
              patch("app.services.storage_audit.get_milvus", return_value=MilvusFixture())):
            audit = await storage_audit(self.db, self.settings, 10)
        kinds = {row["kind"] for row in audit["issues"]}
        self.assertTrue(audit["dry_run"])
        self.assertTrue({"object_missing", "object_without_reference_in_sample", "vector_count_mismatch",
                         "vectors_without_active_index_in_sample"} <= kinds, kinds)

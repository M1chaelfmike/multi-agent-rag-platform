"""Run true PostgreSQL BM25 and compare against deterministic control ranks."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest import IsolatedAsyncioTestCase, skipUnless
from uuid import uuid4

from sqlalchemy.dialects.postgresql import insert

from app.core.config import Settings
from app.db.session import DatabaseManager
from app.db.settings import DatabaseSettings
from app.models.business import Document, DocumentArtifact, KnowledgeBase, KnowledgeBaseDocument, ProcessingRun, SourceFile
from app.models.chunks import ChunkBuild, DocumentChunk
from app.services.kb_embedding import write_binding
from app.services.keyword_retrieval import keyword_search, reciprocal_rank_fusion
from app.services.model_registry import select_model
from app.services.p5_vector_index import stable_index_id
from app.services.p5_vector_search import load_scope
from app.services.vector_index_jobs import collection_for_snapshot, write_index
from scripts.evaluate_retrieval import control_vector, metrics, tokens


@skipUnless(os.getenv("KB_V3_DB_TEST") == "1", "requires disposable PostgreSQL")
class KeywordIntegration(IsolatedAsyncioTestCase):
    async def test_fixed_evidence_fixture(self):
        data = json.loads(Path(__file__).with_name("fixtures").joinpath("v3_retrieval.json").read_text(encoding="utf-8"))
        db = DatabaseManager(DatabaseSettings(_env_file=None))
        self.addAsyncCleanup(db.dispose)
        settings = Settings(_env_file=None)
        binding = select_model(settings, "embedding", "local", settings.EMBEDDING_MODEL).snapshot()
        kb = uuid4()
        by_doc = defaultdict(list)
        for chunk in data["chunks"]:
            by_doc[chunk["document"]].append(chunk)
        evidence_ids = {}
        async with db.session_factory.begin() as session:
            session.add(KnowledgeBase(id=kb, name="retrieval-fixture"))
        async with db.engine.begin() as conn:
            await write_binding(conn, kb, binding)
        for document_chunks in by_doc.values():
            await self.add_ready_document(db, kb, binding, document_chunks, evidence_ids)
        await self.add_ready_document(db, None, binding, [{
            "id": "out-of-scope", "text": "EMW-240 BLE AUC sensitivity 0.94 0.88 electrode placement 运动伪影 心律失常",
        }], evidence_ids)
        scope = await load_scope(db, kb)
        self.assertEqual(scope["index_count"], 3)
        reports = defaultdict(dict)
        text_by_id = {row["id"]: row["text"] for row in data["chunks"]}
        for query in data["queries"]:
            q = query["query"]
            start = perf_counter()
            dense_ids = control_vector(q, data["chunks"], 10)
            dense = [{"chunk_id": key, "vector_rank": i} for i, key in enumerate(dense_ids, 1)]
            dense_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            keyword = await keyword_search(db, kb, scope, q, 10)
            keyword_ms = (perf_counter() - start) * 1000
            keyword = [{**item, "chunk_id": evidence_ids[item["chunk_id"]]} for item in keyword]
            self.assertNotIn("out-of-scope", [item["chunk_id"] for item in keyword])
            self.assertTrue(set(query["relevance"]) & {item["chunk_id"] for item in keyword[:5]}, query["id"])
            start = perf_counter()
            hybrid = reciprocal_rank_fusion(dense, keyword, 60)
            hybrid_ms = dense_ms + keyword_ms + (perf_counter() - start) * 1000
            self.assertEqual(len(hybrid), len({item["chunk_id"] for item in hybrid}))
            for label, rows, spent in (("dense_control", dense, dense_ms), ("pg_bm25", keyword, keyword_ms),
                                       ("hybrid_control", hybrid, hybrid_ms)):
                reports[label][query["id"]] = {"chunks": [row["chunk_id"] for row in rows], "elapsed_ms": spent}
                if label != "pg_bm25":
                    started = perf_counter()
                    terms = Counter(tokens(q))
                    rescored = sorted(rows, key=lambda item: -len(terms & Counter(tokens(text_by_id[item["chunk_id"]]))))
                    rerank_ms = (perf_counter() - started) * 1000
                    reports[label + "_with_control_rerank"][query["id"]] = {
                        "chunks": [row["chunk_id"] for row in rescored], "elapsed_ms": spent + rerank_ms,
                        "rerank_ms": rerank_ms}
        print("V3_RETRIEVAL_METRICS " + json.dumps(
            {mode: metrics(run, data["queries"], 5) for mode, run in reports.items()}, sort_keys=True), flush=True)

    async def add_ready_document(self, db, kb, binding, chunks, ids):
        source, doc, run, artifact, build = (uuid4() for _ in range(5))
        async with db.session_factory.begin() as session:
            session.add(SourceFile(id=source, sha256=source.hex * 2, size_bytes=14))
            await session.flush()
            session.add(Document(id=doc, source_file_id=source))
            await session.flush()
            session.add(ProcessingRun(id=run, document_id=doc, status="completed", pipeline_version="fixture",
                                      processing_fingerprint="fixture"))
            if kb:
                session.add(KnowledgeBaseDocument(kb_id=kb, document_id=doc))
            await session.flush()
            session.add(DocumentArtifact(id=artifact, document_id=doc, processing_run_id=run, artifact_type="final_markdown",
                        bucket="fixture", object_key=str(artifact), sha256="a" * 64, size_bytes=20))
            await session.flush()
            await session.execute(insert(ChunkBuild).values(id=build, document_id=doc, processing_run_id=run,
                source_artifact_id=artifact, markdown_sha256="a"*64, chunker_version="fixture", config_sha256="b"*64,
                config_json={}, status="completed", chunk_count=len(chunks)))
            for i, chunk in enumerate(chunks):
                chunk_id = uuid4()
                ids[str(chunk_id)] = chunk["id"]
                value = chunk["text"]
                await session.execute(insert(DocumentChunk).values(id=chunk_id, chunk_build_id=build, chunk_index=i,
                    chunk_text=value, content_sha256=hashlib.sha256(value.encode()).hexdigest(), heading_path=[],
                    block_kinds=["paragraph"], source_start_line=i+1, source_end_line=i+1, is_oversized=False,
                    char_count=len(value)))
        if kb:
            plan = {"source_file_id": str(source), "document_id": str(doc), "collection_name": collection_for_snapshot(binding),
                    "embedding_model": binding["model"], "embedding_dim": binding["dimension"], "chunk_count_requested": len(chunks)}
            async with db.engine.begin() as conn:
                await write_index(conn, kb, plan, build, stable_index_id(kb, source), uuid4(), binding)

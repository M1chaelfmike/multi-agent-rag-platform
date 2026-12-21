"""Exercise the read-only lineage query with isolated in-memory rows."""
import asyncio
from types import SimpleNamespace

from sqlalchemy import create_engine, text

from app.services.embedding_freshness import completed_document_stage


def test_current_source_and_effective_build_milestones():
    with create_engine("sqlite://").connect() as conn:
        async def execute(statement, params):
            return conn.execute(statement, params)

        db = SimpleNamespace(execute=execute)
        result = SimpleNamespace(document_id="doc", processing_doc_id="proc",
                                 current_source_version_id="new", builds=[], status="FAILED")

        def stage():
            return asyncio.run(completed_document_stage(db, result))

        for table in (
            "v5_document_markdown_versions(document_id, source_version_id, markdown_id, pipeline_run_id)",
            "v5_artifacts(artifact_id, doc_id, kind, state, object_id, generation)",
            "stored_objects(object_id, generation, state)",
            "v5_runs(run_id, doc_id, snapshot)",
            "v5_chunk_builds(build_id, markdown_id, doc_id)",
        ):
            conn.execute(text(f"CREATE TABLE {table}"))
        assert stage() == "UPLOAD"
        conn.execute(text("INSERT INTO v5_document_markdown_versions VALUES ('doc','old','md','run')"))
        conn.execute(text("INSERT INTO v5_artifacts VALUES ('md','proc','markdown','verified','obj',1)"))
        conn.execute(text("INSERT INTO stored_objects VALUES ('obj',1,'live')"))
        assert stage() == "UPLOAD"
        conn.execute(text("UPDATE v5_document_markdown_versions SET source_version_id='new'"))
        assert stage() == "MARKDOWN"
        conn.execute(text("""INSERT INTO v5_runs VALUES ('run','proc','{"markdown_kind":"vlm_captioned"}')"""))
        assert stage() == "VLM_CAPTION"
        conn.execute(text("INSERT INTO v5_chunk_builds VALUES ('a','md','proc'),('b','md','proc')"))
        a, b = [SimpleNamespace(build_id=i, embedding_ready=False, dense_ready=False,
                                current_ready=False) for i in ("a", "b")]
        result.builds = [a, b]
        assert stage() == "CHUNK"
        a.embedding_ready = a.dense_ready = a.current_ready = True
        assert stage() == "CHUNK"
        b.embedding_ready = True
        assert stage() == "EMBEDDING"
        b.dense_ready = True
        assert stage() == "MILVUS"
        b.current_ready = True
        assert stage() == "PUBLISHED"
        conn.execute(text("UPDATE stored_objects SET state='deleted'"))
        assert stage() == "UPLOAD"

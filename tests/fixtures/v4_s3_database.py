"""Seed and inspect disposable migration databases. All provider responses are fixtures."""
import asyncio
from base64 import b64decode
from uuid import UUID, uuid4
import json
import sys
from unittest.mock import patch

from alembic.migration import MigrationContext
from alembic.operations import Operations
from httpx import AsyncClient, MockTransport, Response
import pymupdf
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.core.config import Settings
from app.schemas.model_dispatch import ModelDraft, ModelPatch
from app.services import model_directory as registry
from app.services.model_registry import caption_snapshot, select_model
from tests.test_kb_embedding_integration import seed_index, seed_legacy
from tests.test_v4_s3_model_registry import OPERATOR, fixture_database


HISTORICAL_TABLES = (
    "knowledge_bases", "processing_runs", "processing_run_model_configs", "chunk_builds", "document_chunks",
    "knowledge_base_embedding_configs", "knowledge_base_vector_indexes", "vector_index_model_configs",
    "vector_index_jobs", "knowledge_base_embedding_rebuilds", "document_artifacts", "chunk_keyword_data",
)


def fixture_response(request):
    payload = json.loads(request.content)
    route = request.url.path
    if route.endswith("/embeddings"):
        return Response(200, json={"data": [
            {"index": index, "embedding": [1] + [0] * 1023} for index in range(2)
        ]})
    if route.endswith("/rerank"):
        return Response(200, json={"results": [
            {"index": index, "relevance_score": 1 / (index + 1)} for index in range(2)
        ]})
    if isinstance(payload["messages"][0]["content"], str):
        return Response(200, json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]})
    image = payload["messages"][0]["content"][1]["image_url"]["url"]
    pixels = pymupdf.Pixmap(b64decode(image.split(",", 1)[1]))
    colors = {(255, 0, 0): "red", (0, 0, 255): "blue", (0, 255, 0): "green", (255, 255, 0): "yellow"}
    return Response(200, json={"choices": [{"message": {"content": colors[pixels.pixel(0, 0)]}}]})


def client_with_fixture(**kwargs):
    return AsyncClient(transport=MockTransport(fixture_response), **kwargs)


async def verified_vision_pair(db, settings, provider, name):
    """Create new test evidence through the two independent production probes."""
    from app.schemas.model_dispatch import CanonicalModelDraft, ModelMetadata
    from app.services import canonical_model_management as management

    async with db.engine.begin() as conn:
        primary = await management.register(conn, settings, OPERATOR, CanonicalModelDraft(
            provider_id=provider, api_model_name=name, display_name=name, model_type="chat",
            model_metadata=ModelMetadata(input_modalities=["text", "image"])))
    with patch("app.services.model_registry.httpx.AsyncClient", client_with_fixture):
        for capability in ("chat", "vision"):
            outcome = await registry.verify(db, settings, primary["id"], OPERATOR, uuid4(),
                                            canonical_capability=capability)
            assert outcome["attempt"]["status"] == "verified", outcome["attempt"]
    from app.schemas.model_dispatch import CanonicalModelLifecycle
    async with db.engine.begin() as conn:
        chat = await registry.get_model(conn, primary["id"])
        await management.set_lifecycle(conn, settings, primary["id"], OPERATOR,
                                       CanonicalModelLifecycle(row_version=chat["row_version"], state="enabled"))
        chat = await registry.get_model(conn, primary["id"])
        caption = await registry.get_model(conn, primary["legacy_caption_registry_id"])
        assert chat["identity_id"] == caption["identity_id"]
        return chat, caption


async def prepare(db, settings, *, embedding_only=False):
    async with db.engine.begin() as conn:
        if embedding_only:
            await registry.create_model(conn, settings, OPERATOR, ModelDraft(
                provider_id="local", capability="embedding", api_model_name="bge-m3", display_name="BGE fixture"))
        rows = await registry.list_models(conn, settings)
    for row in rows:
        if row["provider_id"] == "deepseek" or row["capability"] == "chat":
            continue
        if embedding_only and (row["provider_id"], row["capability"]) != ("local", "embedding"):
            continue
        with patch("app.services.model_registry.httpx.AsyncClient", client_with_fixture):
            result = await registry.verify(db, settings, row["id"], OPERATOR, uuid4())
        if result["attempt"]["status"] != "verified":
            raise RuntimeError(result["attempt"].get("error") or "fixture verification failed")
        async with db.engine.begin() as conn:
            enabled = await registry.patch_model(conn, settings, row["id"], OPERATOR, ModelPatch(
                row_version=result["model"]["row_version"], enabled=True))
            if row["origin"] == "seed":
                await registry.set_default(conn, settings, row["id"], OPERATOR,
                                           value=True, row_version=enabled["row_version"])
        print(f"qualified {row['provider_id']} {row['capability']} {row['api_model_name']}")


async def seed_history(conn, settings):
    kb_id = uuid4()
    await conn.execute(text("INSERT INTO knowledge_bases(id,name) VALUES (:id,'s3 historical fixture')"), {"id": kb_id})
    embed = select_model(settings, "embedding", "local", "bge-m3").snapshot()
    row = await seed_index(conn, kb_id, embed)
    cap = select_model(settings, "vlm_caption", "local", settings.CDP_LOCAL_VLM_MODEL)
    await conn.execute(text("INSERT INTO processing_run_model_configs (run_id,config) VALUES (:run,:config)")
        .bindparams(bindparam("config", type_=JSONB)), {"run": row["run"], "config": caption_snapshot(cap, settings)})
    await conn.execute(text("INSERT INTO knowledge_base_embedding_configs(kb_id,config) VALUES (:kb,:config)")
        .bindparams(bindparam("config", type_=JSONB)), {"kb": kb_id, "config": embed})
    await conn.execute(text("""INSERT INTO vector_index_jobs
        (id,kb_id,source_file_id,run_id,chunk_build_id,config,status,phase)
        VALUES (:id,:kb,:source,:run,:build,:config,'completed','complete')""")
        .bindparams(bindparam("config", type_=JSONB)), {"id": uuid4(), **row, "config": embed})


async def history_digest(conn):
    for table in HISTORICAL_TABLES:
        data = "to_jsonb(t)-'retrieval_plan'" if table == "knowledge_base_embedding_rebuilds" else "row_to_json(t)"
        count, digest = (await conn.execute(text(f"""SELECT count(*),
            encode(sha256(convert_to(coalesce(string_agg(CAST({data} AS text), E'\\n'
              ORDER BY CAST({data} AS text) COLLATE "C"),''), 'UTF8')),'hex')
            FROM {table} t"""))).one()
        print(f"{table} {count} {digest}")


async def verify_import(conn, settings):
    row = await registry.find_model(conn, "local", "embedding", "bge-m3")
    assert row["origin"] == "historical" and row["legacy_dimensions"] == [1024]
    assert not row["visible"] and row["verification_status"] == "legacy"
    stored = (await conn.execute(text("SELECT config FROM knowledge_base_embedding_configs"))).scalar_one()
    model = await registry.resolve_locked_model(conn, settings, stored, "embedding")
    assert model.registry_id == row["id"] and model.snapshot() == stored
    await conn.execute(text("UPDATE model_registry SET display_name='preserve label' WHERE id=:id"), {"id": row["id"]})
    count = (await conn.execute(text("SELECT count(*) FROM model_registry_events"))).scalar_one()
    def reimport(sync_conn):
        from runpy import run_path
        migration = run_path("alembic/versions/20261130_0011_model_registry.py")
        with Operations.context(MigrationContext.configure(sync_conn)):
            migration["import_identities"]()

    await conn.run_sync(reimport)
    assert (await registry.get_model(conn, row["id"]))["display_name"] == "preserve label"
    assert (await conn.execute(text("SELECT count(*) FROM model_registry_events"))).scalar_one() == count
    print("Historical V1 resolved with original snapshot and mapped UUID, idempotent replay preserved operator values")


async def main(action, *args):
    db = fixture_database()
    settings = Settings(_env_file=None)
    try:
        if action == "seed-embedding":
            await seed_legacy()
            return
        if action in {"prepare", "prepare-embedding"}:
            await prepare(db, settings, embedding_only=action == "prepare-embedding")
            return
        async with db.engine.begin() as conn:
            if action == "seed":
                await seed_history(conn, settings)
            elif action == "seed-s4":
                await seed_history(conn, settings)
                kb_id, snapshot = (await conn.execute(text("SELECT kb_id,config FROM knowledge_base_embedding_configs"))).one()
                retired = await seed_index(conn, kb_id, snapshot)
                await conn.execute(text("UPDATE knowledge_base_vector_indexes SET status='retired' WHERE id=:id"),
                                   {"id": retired["index_id"]})
                await conn.execute(text("UPDATE vector_index_jobs SET status='running',phase='embedding'"))
                await conn.execute(text("""INSERT INTO knowledge_base_embedding_rebuilds
                    (id,kb_id,source_fingerprint,config,targets,status,total_chunks)
                    SELECT :id,b.kb_id,b.config->>'fingerprint',b.config,
                           jsonb_build_array(jsonb_build_object('id',x.id,'source_file_id',x.source_file_id,
                               'document_id',x.document_id,'chunk_build_id',x.chunk_build_id,
                               'vector_scope_id',c.vector_scope_id,'chunk_count',x.chunk_count)), 'running', x.chunk_count
                    FROM knowledge_base_embedding_configs b
                    JOIN knowledge_base_vector_indexes x ON x.knowledge_base_id=b.kb_id AND x.status='ready'
                    JOIN vector_index_model_configs c ON c.index_id=x.id"""), {"id": uuid4()})
                await conn.execute(text("CREATE ROLE s4_wrong_role LOGIN PASSWORD 'cdp-isolated-fixture'"))
            elif action == "inject-s4":
                await conn.execute(text("ALTER TABLE knowledge_base_embedding_rebuilds ADD COLUMN retrieval_plan text"))
            elif action == "clean-s4":
                assert (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one() == "20261130_0011"
                assert (await conn.execute(text("SELECT to_regclass('knowledge_base_reranker_bindings') IS NULL"))).scalar_one()
                await conn.execute(text("ALTER TABLE knowledge_base_embedding_rebuilds DROP COLUMN retrieval_plan"))
                print("Failed DDL preserved 0011 and rolled back the new reranker table")
            elif action == "check-s4":
                from app.services.p3_schema_compatibility import require_lease_schema
                assert await require_lease_schema(conn) == "20261130_0012"
                assert (await conn.execute(text("SELECT count(*) FROM knowledge_base_reranker_bindings"))).scalar_one() == 0
                assert (await conn.execute(text("SELECT retrieval_plan FROM knowledge_base_embedding_rebuilds"))).scalar_one() is None
                print("0012 accepted by Worker, historical job and KB remained without an S4 reranker plan")
            elif action == "digest":
                await history_digest(conn)
            elif action == "inject":
                await conn.execute(text("CREATE TABLE model_registry_events (fixture_collision int)"))
                await conn.execute(text("CREATE ROLE s3_wrong_role LOGIN PASSWORD 'cdp-isolated-fixture'"))
            elif action == "clean":
                assert (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one() == "20261130_0010"
                assert not await registry.registry_ready(conn)
                await conn.execute(text("DROP TABLE model_registry_events"))
                print("Failed DDL preserved 0010 and rolled back the new directory")
            elif action == "check-import":
                await verify_import(conn, settings)
            elif action == "hold-verify":
                _, _, version = await registry.start_verification(conn, settings, UUID(args[0]), OPERATOR, UUID(args[1]))
            else:
                raise ValueError("Unknown test action")
        if action == "hold-verify":
            print(version, flush=True)
            await asyncio.sleep(120)
    finally:
        await db.dispose()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))

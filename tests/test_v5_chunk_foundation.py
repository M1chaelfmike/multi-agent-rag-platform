"""S7.2 integration checks against the dedicated loopback PostgreSQL instance."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import pytest


DIGEST = bytes(32)
NOW = datetime.now(timezone.utc)
DATABASE = "cdp_v5_s6_check"
REVISION = "20261214_0024"


@asynccontextmanager
async def login(role):
    path = os.getenv("CDP_S72_TEST_CREDENTIALS")
    if not path:
        pytest.skip("Requires credentials for the dedicated S7.2 PostgreSQL instance on port 25434")
    password = json.loads(Path(path).read_text(encoding="utf8"))[role.removeprefix("cdp_v5_")]
    conn = await asyncpg.connect(host="127.0.0.1", port=25434, database=DATABASE, user=role,
                                 password=password, ssl=False, command_timeout=12)
    try:
        identity = await conn.fetchrow("""
            SELECT current_database(), current_user, session_user,
                   EXISTS(SELECT FROM pg_database WHERE datname='cdp_v5_dev'),
                   (SELECT version_num FROM public.alembic_version)
        """)
        assert tuple(identity) == (DATABASE, role, role, False, REVISION)
        yield conn
    finally:
        await conn.close()


async def insert(conn, table, **fields):
    args = ", ".join(f"${index}" for index in range(1, len(fields) + 1))
    await conn.execute(f"INSERT INTO {table} ({', '.join(fields)}) VALUES ({args})", *fields.values())


async def rejected(conn, code, statement, *args):
    with pytest.raises(asyncpg.PostgresError) as error:
        async with conn.transaction():
            await conn.execute(statement, *args)
    assert error.value.sqlstate == code


async def stored_object(conn, backend="local"):
    key = uuid4()
    generation = await conn.fetchval("SELECT nextval('storage_generation')")
    await insert(conn, "stored_objects", object_id=key, generation=generation, backend=backend,
                 object_key=str(key), object_version="1", checksum=DIGEST, size=1, state="live")
    return key, generation


async def artifact(conn, doc, stage, kind):
    key = uuid4()
    obj, generation = await stored_object(conn)
    await insert(conn, "v5_artifacts", artifact_id=key, doc_id=doc, producer_id=stage, kind=kind, slot="root",
                 reuse_scope_type="document", reuse_scope_key=doc, input_fp=DIGEST, config_fp=DIGEST, model_fp=DIGEST,
                 implementation_rev="1", schema_rev="1", snapshot="{}", sha=DIGEST, size=1, object_id=obj,
                 generation=generation, state="verified", verified_at=NOW)
    return key


async def stage(conn, doc, run, step):
    key = uuid4()
    await insert(conn, "v5_stages", stage_id=key, doc_id=doc, run_id=run, step=step,
                 partition="root", due=NOW, priority=0, state="queued")
    return key


async def seed(conn):
    data = SimpleNamespace(actor=uuid4(), service=uuid4(), content=uuid4(), kb=uuid4(),
                           other_kb=uuid4(), doc=uuid4(), other_doc=uuid4(), low_run=uuid4(), run=uuid4())
    for key, kind in ((data.actor, "user"), (data.service, "service")):
        await insert(conn, "principals", principal_id=key, issuer="s72", subject=str(key), kind=kind, status="active")
    obj, generation = await stored_object(conn)
    await insert(conn, "contents", content_id=data.content, domain=str(data.doc), sha256=DIGEST, size=1,
                 object_id=obj, generation=generation, state="verified")
    for kb, doc in ((data.kb, data.doc), (data.other_kb, data.other_doc)):
        await insert(conn, "v5_knowledge_bases", kb_id=kb, owner_id=data.actor, slug=str(kb), state="active", settings="{}")
        await insert(conn, "kb_documents", kb_document_id=doc, kb_id=kb, content_id=data.content,
                     creator_id=data.actor, name="S7 fixture", state="active", metadata="{}")
    await run(conn, data, data.low_run, 1, 2, 1)
    await run(conn, data, data.run, 2, 4, 7)
    data.parse_step = await stage(conn, data.doc, data.low_run, "parse")
    data.vlm_step = await stage(conn, data.doc, data.low_run, "vlm_markdown")
    data.chunk_step = await stage(conn, data.doc, data.run, "chunk")
    data.embed_step = await stage(conn, data.doc, data.run, "embedding_index")
    data.parse = await artifact(conn, data.doc, data.parse_step, "parse")
    data.caption_set = await artifact(conn, data.doc, data.vlm_step, "set")
    data.markdown = await artifact(conn, data.doc, data.vlm_step, "markdown")
    await insert(conn, "v5_markdown_versions", artifact_id=data.markdown, doc_id=data.doc,
                 parse_id=data.parse, caption_set_id=data.caption_set)
    data.build = await artifact(conn, data.doc, data.chunk_step, "build")
    await insert(conn, "v5_chunk_builds", build_id=data.build, doc_id=data.doc, markdown_id=data.markdown,
                 strategy_rev="1", params_hash=DIGEST, count=1)
    data.embed = await artifact(conn, data.doc, data.embed_step, "embedding")
    await insert(conn, "v5_embeddings", embedding_id=data.embed, doc_id=data.doc, build_id=data.build,
                 model_rev="model-1", dim=8, manifest_sha=DIGEST)
    data.dense, data.dense_generation = await stored_object(conn, "milvus")
    data.lexical, _ = await stored_object(conn, "lexical")
    data.index = uuid4()
    await insert(conn, "v5_index_versions", index_id=data.index, kb_id=data.kb, doc_id=data.doc,
                 build_id=data.build, embedding_id=data.embed, generation=1, binding_rev=0, space_generation=1,
                 scope=str(data.index), fp=DIGEST, metadata_rev=0, dense_id=data.dense, lexical_ref=data.lexical, state="ready")
    return data


async def run(conn, data, key, generation, target, mask):
    await insert(conn, "v5_runs", run_id=key, doc_id=data.doc, actor_id=data.actor, content_id=data.content,
                 request_key=str(key), request_digest=DIGEST, target=target, mode="advance",
                 snapshot="{}", completed_mask=mask, publish_generation=generation, run_state="queued",
                 service_id=data.service, service_epoch=0, actor_epoch=0, delegated_action="process")


async def parallel_build(conn, data, *, generation, new_markdown=False):
    key = uuid4()
    await run(conn, data, key, generation, 3, 3)
    markdown = data.markdown
    if new_markdown:
        vlm = await stage(conn, data.doc, key, "vlm_markdown")
        markdown = await artifact(conn, data.doc, vlm, "markdown")
        await insert(conn, "v5_markdown_versions", artifact_id=markdown, doc_id=data.doc, parse_id=data.parse,
                     caption_set_id=data.caption_set)
    producer = await stage(conn, data.doc, key, "chunk")
    build = await artifact(conn, data.doc, producer, "build")
    await insert(conn, "v5_chunk_builds", build_id=build, doc_id=data.doc, markdown_id=markdown,
                 strategy_rev="1", params_hash=DIGEST, count=1)
    return build


async def integrity():
    async with login("cdp_v5_migrator") as conn:
        async with conn.transaction():
            g = await seed(conn)
            another = await parallel_build(conn, g, generation=3)
            other_markdown = await parallel_build(conn, g, generation=4, new_markdown=True)
            other = await seed(conn)
            embedding = await artifact(conn, g.doc, g.chunk_step, "embedding")
            await insert(conn, "v5_embeddings", embedding_id=embedding, doc_id=g.doc, build_id=g.build,
                         model_rev="model-2", dim=16, manifest_sha=DIGEST)
            for build, seq in ((g.build, 0), (g.build, 1), (another, 0), (other_markdown, 0), (other.build, 0)):
                await insert(conn, "v5_chunks", chunk_id=uuid4(), build_id=build, seq=seq,
                             sha=DIGEST, text="same", span="{}", metadata_rev=0, metadata="{}")
            assert await conn.fetchval("SELECT count(*) FROM v5_embeddings WHERE build_id=$1", g.build) == 2
            await rejected(conn, "23505", """
                INSERT INTO v5_chunks SELECT gen_random_uuid(),build_id,seq,sha,text,span,metadata_rev,metadata
                FROM v5_chunks WHERE build_id=$1 AND seq=0
            """, g.build)
            await rejected(conn, "23503", "UPDATE v5_chunk_builds SET doc_id=$1 WHERE build_id=$2", g.other_doc, g.build)
            await rejected(conn, "23503", "UPDATE v5_chunk_builds SET markdown_id=$1 WHERE build_id=$2",
                           other.markdown, g.build)
            await rejected(conn, "23503", "UPDATE v5_chunk_builds SET build_id=$1 WHERE build_id=$2", g.parse, another)
            await rejected(conn, "23503", "UPDATE v5_embeddings SET embedding_id=$1 WHERE embedding_id=$2", g.parse, g.embed)
            await rejected(conn, "23514", "UPDATE v5_embeddings SET dim=0 WHERE embedding_id=$1", g.embed)
            await rejected(conn, "23503", "UPDATE v5_embeddings SET doc_id=$1 WHERE embedding_id=$2", g.other_doc, g.embed)
            for column, value, code in (("kb_id", g.other_kb, "23503"), ("doc_id", g.other_doc, "23503"),
                                        ("build_id", another, "23503"), ("embedding_id", uuid4(), "23503"),
                                        ("dense_id", uuid4(), "23503"), ("lexical_ref", uuid4(), "23503"),
                                        ("lexical_ref", g.dense, "23514"), ("lexical_ref", None, "23514")):
                await rejected(conn, code, f"UPDATE v5_index_versions SET {column}=$1 WHERE index_id=$2", value, g.index)
            second_dense, _ = await stored_object(conn, "milvus")
            index_copy = """
                INSERT INTO v5_index_versions SELECT gen_random_uuid(),kb_id,doc_id,build_id,embedding_id,
                    $2,binding_rev,space_generation,$3,fp,metadata_rev,$4,NULL,'staging'
                FROM v5_index_versions WHERE index_id=$1
            """
            await rejected(conn, "23505", index_copy, g.index, 2, str(g.index), second_dense)
            await rejected(conn, "23505", index_copy, g.index, 1, str(uuid4()), second_dense)
            assert await conn.execute(index_copy, g.index, 2, str(uuid4()), second_dense) == "INSERT 0 1"


def test_schema_integrity():
    asyncio.run(integrity())


async def version(conn, g, milestone):
    key = uuid4()
    await insert(conn, "v5_versions", version_id=key, doc_id=g.doc, run_id=g.run if milestone >= 3 else g.low_run,
                 publish_generation=2 if milestone >= 3 else 1, milestone=milestone, parse_id=g.parse,
                 markdown_id=g.markdown if milestone >= 2 else None, build_id=g.build if milestone >= 3 else None,
                 embedding_id=g.embed if milestone == 4 else None, index_id=g.index if milestone == 4 else None,
                 state="candidate")
    return key


async def version_compatibility():
    async with login("cdp_v5_migrator") as conn, conn.transaction():
        g = await seed(conn)
        first, second, third, fourth = [await version(conn, g, milestone) for milestone in range(1, 5)]
        await rejected(conn, "23514", "UPDATE v5_versions SET markdown_id=$1 WHERE version_id=$2", g.markdown, first)
        await rejected(conn, "23514", "UPDATE v5_versions SET build_id=$1 WHERE version_id=$2", g.build, second)
        await rejected(conn, "23514", "UPDATE v5_versions SET build_id=NULL WHERE version_id=$1", third)
        await rejected(conn, "23503", "UPDATE v5_versions SET markdown_id=$1 WHERE version_id=$2", g.parse, third)
        await rejected(conn, "23514", "UPDATE v5_versions SET embedding_id=NULL WHERE version_id=$1", fourth)
        await rejected(conn, "23503", "UPDATE v5_versions SET index_id=$1 WHERE version_id=$2", uuid4(), fourth)
        await rejected(conn, "23505", "UPDATE v5_versions SET milestone=1,markdown_id=NULL WHERE version_id=$1", second)
        await conn.execute("UPDATE v5_versions SET state='published' WHERE version_id=$1", fourth)
        await conn.execute("""
            UPDATE kb_documents SET candidate_version_id=$2,display_version_id=$3,retrieval_version_id=$3
            WHERE kb_document_id=$1
        """, g.doc, third, fourth)
        await rejected(conn, "23514", "UPDATE kb_documents SET retrieval_version_id=$2 WHERE kb_document_id=$1",
                       g.doc, third)
        await insert(conn, "pins", pin_id=uuid4(), index_id=g.index, object_id=g.dense,
                     generation=g.dense_generation, purpose="publication")
        await rejected(conn, "23503", "UPDATE pins SET index_id=$2 WHERE index_id=$1", g.index, uuid4())


def test_version_compatibility():
    asyncio.run(version_compatibility())


async def acl():
    async with login("cdp_v5_migrator") as conn, conn.transaction():
        g = await seed(conn)
        high_version = await version(conn, g, 4)
        pin = uuid4()
        await insert(conn, "pins", pin_id=pin, index_id=g.index, object_id=g.dense,
                     generation=g.dense_generation, purpose="publication")
    async with login("cdp_v5_app") as conn, conn.transaction():
        for table in ("v5_chunk_builds", "v5_chunks", "v5_embeddings", "v5_index_versions"):
            await rejected(conn, "42501", f"INSERT INTO {table} DEFAULT VALUES")
            await rejected(conn, "42501", f"DELETE FROM {table} WHERE false")
        await rejected(conn, "42501", "UPDATE v5_index_versions SET state='ready' WHERE index_id=$1", g.index)
        await rejected(conn, "42501", """
            INSERT INTO v5_runs (run_id,doc_id,actor_id,content_id,request_key,request_digest,target,mode,
                snapshot,publish_generation,run_state,service_id,service_epoch,actor_epoch,delegated_action)
            VALUES(gen_random_uuid(),$1,$2,$3,'s72-blocked',$4,3,'rebuild','{}',3,'queued',$5,0,0,'process')
        """, g.doc, g.actor, g.content, DIGEST, g.service)
        await rejected(conn, "42501", """
            INSERT INTO v5_stages(stage_id,doc_id,run_id,step,partition,due,priority,state)
            VALUES(gen_random_uuid(),$1,$2,'chunk','root',now(),0,'queued')
        """, g.doc, g.low_run)
        await rejected(conn, "42501", """
            INSERT INTO v5_artifacts SELECT gen_random_uuid(),doc_id,producer_id,'embedding',slot,reuse_scope_type,
                reuse_scope_key,input_fp,config_fp,model_fp,implementation_rev,schema_rev,snapshot,sha,size,
                object_id,generation,state,verified_at FROM v5_artifacts WHERE artifact_id=$1
        """, g.parse)
        await rejected(conn, "42501", """
            INSERT INTO v5_versions SELECT gen_random_uuid(),doc_id,run_id,publish_generation,milestone,parse_id,
                markdown_id,build_id,embedding_id,index_id,state FROM v5_versions WHERE version_id=$1
        """, high_version)
        await rejected(conn, "42501", """
            INSERT INTO pins(pin_id,index_id,object_id,generation,purpose)
            VALUES(gen_random_uuid(),$1,$2,$3,'publication')
        """, g.index, g.dense, g.dense_generation)
        await rejected(conn, "42501", """
            INSERT INTO kb_documents(kb_document_id,kb_id,content_id,creator_id,name,state,metadata,
                display_version_id,retrieval_version_id)
            VALUES($1,$2,$3,$4,'blocked','active','{}',$5,$5)
        """, g.doc, g.kb, g.content, g.actor, high_version)
        for table, field, value in (("kb_documents", "target_run_id", g.run),
                                    ("kb_documents", "display_version_id", high_version),
                                    ("kb_documents", "candidate_version_id", high_version),
                                    ("kb_documents", "retrieval_version_id", high_version)):
            await rejected(conn, "42501", f"UPDATE {table} SET {field}=$2 WHERE kb_document_id=$1", g.doc, value)
        await rejected(conn, "42501", """
            INSERT INTO v5_stage_artifacts(doc_id,stage_id,direction,slot,artifact_id)
            VALUES($1,$2,'output','test',$3)
        """, g.doc, g.chunk_step, g.build)
        await rejected(conn, "42501", """
            INSERT INTO v5_artifact_inputs(doc_id,child_id,ordinal,parent_id,role) VALUES($1,$2,0,$3,'input')
        """, g.doc, g.markdown, g.build)
        assert await conn.execute("UPDATE v5_runs SET completed_mask=15 WHERE run_id=$1", g.run) == "UPDATE 0"
        assert await conn.execute("UPDATE v5_stages SET winner_id=gen_random_uuid() WHERE stage_id=$1",
                                  g.chunk_step) == "UPDATE 0"
        assert await conn.execute("UPDATE v5_versions SET state='published' WHERE version_id=$1",
                                  high_version) == "UPDATE 0"
        assert await conn.execute("UPDATE pins SET released_at=now() WHERE pin_id=$1", pin) == "UPDATE 0"
        assert await conn.execute("UPDATE v5_runs SET completed_mask=3 WHERE run_id=$1", g.low_run) == "UPDATE 1"
        assert await conn.execute("UPDATE v5_stages SET due=now() WHERE stage_id=$1", g.vlm_step) == "UPDATE 1"


def test_application_acl():
    asyncio.run(acl())

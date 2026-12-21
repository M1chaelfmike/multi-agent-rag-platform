"""S7.6 PG17 integration: immutable snapshots, generations, switching and reads.

The module runs only against a disposable database whose name begins
``cdp_v5_s76_``. It uses real PostgreSQL sessions and transactions. Milvus is
represented by the existing typed Dense adapter boundary because S7.6 changes
no physical vector storage.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import secrets
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.repositories import index_versions as repo
from app.services.authentication import resolve_context
from app.services.dense_contract import target_identity, target_scope
from app.services.dense_query import AuthorizedDenseQuery
from app.services.embedding_contract import REVISION, Space, computation
from app.services.index_version_contract import (
    IncompatibleVectorSpace,
    IndexVersionConflict,
    InvalidIndexVersion,
    StaleCurrentVersion,
    UnsealedDenseResource,
    UnregisteredDenseResource,
    VectorSpaceIdentity,
)
from app.services.index_versions import IndexVersionService
from app.services.milvus_filter import DenseFilter, DenseFilterPlan, DenseScope
from app.services.private_assets import Assets
from app.services.published_dense_query import PublishedDenseQuery


DATABASE = "cdp_v5_dense_v1"
DIGEST = b"d" * 32


@dataclass
class Actor:
    principal_id: UUID
    token: str


@dataclass
class Environment:
    factory: async_sessionmaker
    app_factory: async_sessionmaker
    engine: object
    app_engine: object


@dataclass(frozen=True)
class DenseFixture:
    object_id: UUID
    doc_id: UUID
    build_id: UUID
    embedding_id: UUID
    attempt_id: UUID
    dense_scope: str
    vector_space: VectorSpaceIdentity
    chunk_id: UUID
    chunk_sha: str


@pytest_asyncio.fixture
async def env():
    raw = os.environ.get("DATABASE_URL", "")
    if "/cdp_v5_s76_" not in raw:
        pytest.skip("requires the disposable S7.6 PG17 database")
    url = make_url(raw)
    app_url = url.set(username="cdp_v5_app")
    engine = create_async_engine(url, pool_size=12, max_overflow=4)
    app_engine = create_async_engine(app_url, pool_size=8, max_overflow=4)
    yield Environment(
        async_sessionmaker(engine, expire_on_commit=False),
        async_sessionmaker(app_engine, expire_on_commit=False),
        engine,
        app_engine,
    )
    await engine.dispose()
    await app_engine.dispose()


async def _actor(db, *, can_view_confidential=False) -> Actor:
    principal = uuid4()
    token = secrets.token_urlsafe(32)
    await db.execute(text("""
        INSERT INTO principals(
            principal_id,issuer,subject,kind,status,auth_epoch
        ) VALUES(:p,'local',:subject,'user','active',0)
    """), {"p": principal, "subject": "user-" + str(principal)})
    await db.execute(text("""
        INSERT INTO user_accounts(user_id,name,role,status,can_view_confidential)
        VALUES(:p,'S7.6 test actor','USER','ACTIVE',:confidential)
    """), {"p": principal, "confidential": can_view_confidential})
    await db.execute(text("""
        INSERT INTO identity_sessions(
            session_id,user_id,token_digest,epoch,expiry
        ) VALUES(:s,:p,:digest,0,clock_timestamp()+interval '2 hours')
    """), {
        "s": uuid4(), "p": principal, "digest": sha256(token.encode()).digest(),
    })
    return Actor(principal, token)


async def _object(db, *, backend="local", key=None, state="live",
                  attempt_id=None, checksum=DIGEST, size=1) -> tuple[UUID, int]:
    object_id = uuid4()
    generation = await db.scalar(text("SELECT nextval('storage_generation')"))
    await db.execute(text("""
        INSERT INTO stored_objects(
            object_id,generation,backend,object_key,object_version,
            checksum,size,state,attempt_id
        ) VALUES(:o,:g,:backend,:key,'1',:checksum,:size,:state,:attempt)
    """), {
        "o": object_id,
        "g": generation,
        "backend": backend,
        "key": key or str(object_id),
        "checksum": checksum,
        "size": size,
        "state": state,
        "attempt": attempt_id,
    })
    return object_id, generation


async def _knowledge_base(env, count=1):
    async with env.factory.begin() as db:
        # kb_documents are confidential by default. Keep that protection intact.
        actor = await _actor(db, can_view_confidential=True)
        outsider = await _actor(db)
        kb = uuid4()
        await db.execute(text("""
            INSERT INTO v5_knowledge_bases(
                kb_id,owner_id,slug,confidential,state,settings
            ) VALUES(:kb,:owner,:slug,false,'active','{}')
        """), {
            "kb": kb, "owner": actor.principal_id, "slug": "s76-" + kb.hex,
        })
        # A private KB requires explicit membership even for its original owner.
        await db.execute(text("""
            INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
            VALUES(:grant,:actor,:kb,'view','allow')
        """), {"grant": uuid4(), "actor": actor.principal_id, "kb": kb})
        docs = []
        for index in range(count):
            object_id, generation = await _object(db, key="source-" + uuid4().hex)
            content_id, doc_id = uuid4(), uuid4()
            await db.execute(text("""
                INSERT INTO contents(
                    content_id,domain,sha256,size,object_id,generation,state
                ) VALUES(:c,:domain,:sha,1,:o,:g,'verified')
            """), {
                "c": content_id, "domain": "s76-" + content_id.hex,
                "sha": sha256(content_id.bytes).digest(),
                "o": object_id, "g": generation,
            })
            await db.execute(text("""
                INSERT INTO kb_documents(
                    kb_document_id,kb_id,content_id,creator_id,name,state,metadata
                ) VALUES(:doc,:kb,:content,:creator,:name,'active','{}')
            """), {
                "doc": doc_id, "kb": kb, "content": content_id,
                "creator": actor.principal_id, "name": "document-" + str(index),
            })
            for action in ("view", "search"):
                await db.execute(text("""
                    INSERT INTO resource_grants(
                        grant_id,grantee_id,doc_id,action,effect
                    ) VALUES(:g,:actor,:doc,:action,'allow')
                """), {
                    "g": uuid4(), "actor": actor.principal_id,
                    "doc": doc_id, "action": action,
                })
            docs.append(doc_id)
    return actor, outsider, kb, docs


async def _artifact(db, *, doc, producer, kind, object_id, generation):
    artifact = uuid4() if kind not in ("build", "embedding") else None
    return artifact, producer, object_id, generation


async def _dense_resource(env, *, kb, doc, actor: Actor, space: Space,
                          model_revision=REVISION, state="live",
                          generation=None, build_id=None, chunk_id=None,
                          text_value=None) -> DenseFixture:
    build_id = build_id or uuid4()
    embedding_id = uuid4()
    attempt_id = uuid4()
    chunk_id = chunk_id or uuid4()
    text_value = text_value or "S7.6 chunk " + chunk_id.hex
    chunk_sha = sha256(text_value.encode()).digest()
    build = SimpleNamespace(
        doc_id=doc, build_id=build_id, artifact_sha=sha256(build_id.bytes).digest(),
        count=1,
    )
    chunks = [SimpleNamespace(
        chunk_id=chunk_id, build_id=build_id, seq=0,
        text=text_value, sha=chunk_sha,
    )]
    spec = computation(build, chunks, space)
    spec["model"]["revision"] = model_revision
    vector = VectorSpaceIdentity.from_compute(spec)
    manifest_sha = sha256(json.dumps(
        spec, sort_keys=True, separators=(",", ":"),
    ).encode()).digest()
    namespace = f"s76/{attempt_id.hex}/1"
    snapshot = {
        "kind": "cdp-dense/1",
        "database": DATABASE,
        "embedding_id": str(embedding_id),
        "manifest_sha": manifest_sha.hex(),
        "compute": spec,
        "authority": {"kb_id": str(kb), "doc_id": str(doc)},
    }
    async with env.factory.begin() as db:
        if generation is None:
            generation = await db.scalar(text("""
                SELECT greatest(
                    COALESCE((SELECT publish_generation FROM kb_documents
                               WHERE kb_document_id=:doc),0),
                    COALESCE(MAX(publish_generation),0)
                )+1
                  FROM v5_runs WHERE doc_id=:doc
            """), {"doc": doc})
        identity = target_identity(
            kb_id=kb, embedding_id=embedding_id, generation=generation,
            attempt_id=attempt_id, spec=spec, manifest_sha=manifest_sha,
        )
        dense_scope = target_scope(DATABASE, identity, namespace)
        object_key = f"cdp-dense/1/{DATABASE}/g{generation}/d1_{dense_scope}"
        run_id, service = uuid4(), uuid4()
        await db.execute(text("""
            INSERT INTO principals(
                principal_id,issuer,subject,kind,status,auth_epoch
            ) VALUES(:p,'s76-service',:subject,'service','active',0)
        """), {"p": service, "subject": str(service)})
        await db.execute(text("""
            INSERT INTO v5_runs(
                run_id,doc_id,actor_id,content_id,request_key,request_digest,
                target,mode,snapshot,completed_mask,publish_generation,
                publish_eligible,run_state,service_id,service_epoch,
                actor_epoch,delegated_action
            )
            SELECT :run,:doc,:actor,content_id,:key,:digest,4,'rebuild',
                   CAST(:snapshot AS jsonb),7,:generation,false,'succeeded',
                   :service,0,0,'process'
              FROM kb_documents WHERE kb_document_id=:doc
        """), {
            "run": run_id, "doc": doc, "actor": actor.principal_id,
            "key": "dense-" + run_id.hex, "digest": DIGEST,
            "snapshot": json.dumps(snapshot), "generation": generation,
            "service": service,
        })
        stages = {}
        for step in ("parse", "vlm_markdown", "chunk", "embedding_index"):
            stage = uuid4()
            stages[step] = stage
            await db.execute(text("""
                INSERT INTO v5_stages(
                    stage_id,doc_id,run_id,step,partition,due,priority,state
                ) VALUES(:stage,:doc,:run,:step,'root',clock_timestamp(),0,'waiting')
            """), {"stage": stage, "doc": doc, "run": run_id, "step": step})
        await db.execute(text("""
            INSERT INTO v5_attempts(
                attempt_id,run_id,stage_id,worker_id,instance_id,fencing_token,
                heartbeat,lease_expires_at,state,publication_digest,namespace
            ) VALUES(
                :attempt,:run,:stage,:worker,:instance,1,clock_timestamp(),
                clock_timestamp()+interval '2 minutes','succeeded',:digest,:namespace
            )
        """), {
            "attempt": attempt_id, "run": run_id, "stage": stages["embedding_index"],
            "worker": service, "instance": uuid4(), "digest": DIGEST,
            "namespace": namespace,
        })
        await db.execute(text("""
            UPDATE v5_stages
               SET state='succeeded',winner_id=:attempt,
                   attempt_count=1,fencing_token=1
             WHERE stage_id=:stage
        """), {"attempt": attempt_id, "stage": stages["embedding_index"]})

        async def artifact(kind, producer, fixed=None, snapshot=None):
            art = fixed or uuid4()
            obj, obj_gen = await _object(
                db, key=f"{kind}-{art.hex}", size=1,
            )
            await db.execute(text("""
                INSERT INTO v5_artifacts(
                    artifact_id,doc_id,producer_id,kind,slot,reuse_scope_type,
                    reuse_scope_key,input_fp,config_fp,model_fp,implementation_rev,
                    schema_rev,snapshot,sha,size,object_id,generation,state,
                    verified_at
                ) VALUES(
                    :art,:doc,:producer,:kind,'root','document',:doc,
                    :digest,:digest,:digest,'1','1',CAST(:snapshot AS jsonb),
                    :sha,1,:object,
                    :generation,'verified',clock_timestamp()
                )
            """), {
                "art": art, "doc": doc, "producer": producer, "kind": kind,
                "digest": DIGEST, "sha": sha256(art.bytes).digest(),
                "object": obj, "generation": obj_gen,
                "snapshot": json.dumps(snapshot or {}),
            })
            return art

        parse = await artifact("parse", stages["parse"])
        caption_set = await artifact("set", stages["vlm_markdown"])
        markdown = await artifact("markdown", stages["vlm_markdown"])
        await db.execute(text("""
            INSERT INTO v5_markdown_versions(
                artifact_id,doc_id,parse_id,caption_set_id
            ) VALUES(:art,:doc,:parse,:captions)
        """), {
            "art": markdown, "doc": doc, "parse": parse, "captions": caption_set,
        })
        await artifact("build", stages["chunk"], build_id, {
            "compute": {
                "kind": "build",
                "slot": "root",
                "parents": [[
                    "markdown", str(markdown), sha256(markdown.bytes).hexdigest(),
                ]],
            },
        })
        await artifact("embedding", stages["embedding_index"], embedding_id)
        await db.execute(text("""
            INSERT INTO v5_chunk_builds(
                build_id,doc_id,markdown_id,strategy_rev,params_hash,count
            ) VALUES(:build,:doc,:markdown,'1',:digest,1)
        """), {
            "build": build_id, "doc": doc, "markdown": markdown, "digest": DIGEST,
        })
        await db.execute(text("""
            INSERT INTO v5_chunks(
                chunk_id,build_id,seq,sha,text,span,metadata_rev,metadata
            ) VALUES(
                :chunk,:build,0,:sha,:text,CAST(:span AS jsonb),0,'{}'
            )
        """), {
            "chunk": chunk_id, "build": build_id, "sha": chunk_sha,
            "text": text_value, "span": json.dumps({"start": 0, "end": len(text_value)}),
        })
        await db.execute(text("""
            INSERT INTO v5_embeddings(
                embedding_id,doc_id,build_id,model_rev,dim,manifest_sha
            ) VALUES(:embedding,:doc,:build,:revision,:dim,:manifest)
        """), {
            "embedding": embedding_id, "doc": doc, "build": build_id,
            "revision": model_revision, "dim": space.dimension,
            "manifest": manifest_sha,
        })
        await db.execute(text("""
            INSERT INTO v5_stage_artifacts(
                doc_id,stage_id,direction,slot,artifact_id
            ) VALUES(:doc,:stage,'input','embedding/root',:embedding)
        """), {
            "doc": doc, "stage": stages["embedding_index"],
            "embedding": embedding_id,
        })
        object_id, _ = await _object(
            db,
            backend="milvus",
            key=object_key,
            state=state,
            attempt_id=attempt_id,
            checksum=sha256((str(attempt_id) + str(manifest_sha.hex())).encode()).digest(),
            size=space.dimension * 4,
        )
    return DenseFixture(
        object_id, doc, build_id, embedding_id, attempt_id, dense_scope,
        vector, chunk_id, chunk_sha.hex(),
    )


def _space(dimension=4, binding_rev=1, metric="cosine", shard=2):
    return Space(dimension, binding_rev, shard, metric)


async def _create(env, kb, vector, key=None):
    record = await IndexVersionService(env.factory).create(
        kb_id=kb, vector_space=vector, request_key=key or uuid4().hex,
    )
    return record


async def _ready(env, kb, resource, *, key=None):
    version = await _create(env, kb, resource.vector_space, key)
    await IndexVersionService(env.factory).bind(
        version.index_version_id, [resource.object_id],
    )
    return await IndexVersionService(env.factory).validate(version.index_version_id)


class MemoryDenseAdapter:
    database = DATABASE

    def __init__(self, resources):
        self.resources = {item.dense_scope: item for item in resources}
        self.plans: list[DenseFilterPlan] = []

    def filtered_rows(self, plan):
        assert type(plan) is DenseFilterPlan
        assert isinstance(plan.target, DenseScope)
        assert "scope ==" in plan.expression and "attempt_id ==" in plan.expression
        self.plans.append(plan)
        item = self.resources[plan.target.scope]
        return [dict(
            plan.target.physical_identity(),
            pk=1,
            seq=0,
            chunk_id=str(item.chunk_id),
            chunk_sha=item.chunk_sha,
        )]


async def _published_query(env, *, scope_id, selection, actor, resource):
    adapter = MemoryDenseAdapter([resource])
    async with env.app_factory() as db:
        async with db.begin():
            principal = await resolve_context(db, actor.token)
        assert principal is not None
        authorized = AuthorizedDenseQuery(
            Assets(db, principal, actor.token, object()), adapter,
        )
        return await PublishedDenseQuery(authorized).query(scope_id, selection), adapter


@pytest.mark.asyncio
async def test_01_multi_document_build_snapshot_and_idempotence(env):
    actor, _, kb, docs = await _knowledge_base(env, 2)
    first = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    )
    second = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    )
    third = await _dense_resource(
        env, kb=kb, doc=docs[1], actor=actor, space=_space(),
    )
    service = IndexVersionService(env.factory)
    version = await service.create(
        kb_id=kb, vector_space=first.vector_space, request_key="snapshot-once",
    )
    replay = await service.create(
        kb_id=kb, vector_space=first.vector_space, request_key="snapshot-once",
    )
    assert replay == version
    bound = await service.bind(
        version.index_version_id,
        [third.object_id, second.object_id, first.object_id, first.object_id],
    )
    assert len(bound) == 3 and len({item.doc_id for item in bound}) == 2
    assert len({item.build_id for item in bound}) == 3
    assert await service.bind(
        version.index_version_id,
        [first.object_id, second.object_id, third.object_id],
    ) == bound
    ready = await service.validate(version.index_version_id)
    assert ready.state == "ready" and ready.generation > 0


@pytest.mark.asyncio
async def test_02_generation_allocation_uses_two_independent_sessions(env):
    actor, _, kb, docs = await _knowledge_base(env)
    temporary = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(6, 1),
    )
    async with env.factory.begin() as db:
        scope = await repo.ensure_scope(db, kb, temporary.vector_space)
    barrier = asyncio.Barrier(2)

    async def allocate():
        async with env.factory.begin() as db:
            pid = await db.scalar(text("SELECT pg_backend_pid()"))
            await barrier.wait()
            generation = await repo.allocate_generation(db, scope.scope_id)
            return pid, generation

    allocated = await asyncio.gather(allocate(), allocate())
    assert len({pid for pid, _ in allocated}) == 2
    assert sorted(generation for _, generation in allocated) == [1, 2]
    for pid, generation in allocated:
        assert isinstance(pid, int)
        async with env.factory.begin() as db:
            locked = await repo.get_scope(db, scope.scope_id, lock=True)
            created = await repo.insert_version(
                db, locked, generation, "concurrent-" + str(generation),
                sha256(str(generation).encode()).digest(),
            )
            assert created is not None and created.generation == generation
    async with env.factory.begin() as db:
        assert await db.scalar(text("""
            SELECT count(DISTINCT generation) FROM v5_dense_index_versions
             WHERE scope_id=:scope
        """), {"scope": scope.scope_id}) == 2


@pytest.mark.asyncio
async def test_03_cross_scope_generation_isolation(env):
    actor, _, kb, docs = await _knowledge_base(env, 2)
    left = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(4, 1),
    )
    right = await _dense_resource(
        env, kb=kb, doc=docs[1], actor=actor, space=_space(5, 1),
    )
    service = IndexVersionService(env.factory)
    a1 = await service.create(kb_id=kb, vector_space=left.vector_space, request_key="a1")
    b1 = await service.create(kb_id=kb, vector_space=right.vector_space, request_key="b1")
    b2 = await service.create(kb_id=kb, vector_space=right.vector_space, request_key="b2")
    a2 = await service.create(kb_id=kb, vector_space=left.vector_space, request_key="a2")
    assert (a1.generation, a2.generation, b1.generation, b2.generation) == (1, 2, 1, 2)
    assert a1.scope_id != b1.scope_id


@pytest.mark.asyncio
async def test_04_dense_binding_preserves_complete_lineage(env):
    actor, _, kb, docs = await _knowledge_base(env)
    item = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    )
    version = await _create(env, kb, item.vector_space)
    bound = (await IndexVersionService(env.factory).bind(
        version.index_version_id, [item.object_id],
    ))[0]
    assert (
        bound.stored_object_id, bound.doc_id, bound.build_id,
        bound.embedding_id, bound.attempt_id, bound.dense_scope,
    ) == (
        item.object_id, item.doc_id, item.build_id,
        item.embedding_id, item.attempt_id, item.dense_scope,
    )
    assert bound.vector_space.compatible_with(item.vector_space)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["model_revision", "binding_revision", "metric"])
async def test_05_incompatible_vector_space_rejected(env, change):
    actor, _, kb, docs = await _knowledge_base(env, 2)
    left = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(4, 1, "cosine"),
    )
    if change == "model_revision":
        right = await _dense_resource(
            env, kb=kb, doc=docs[1], actor=actor, space=_space(4, 1, "cosine"),
            model_revision=REVISION + "-other",
        )
    elif change == "binding_revision":
        right = await _dense_resource(
            env, kb=kb, doc=docs[1], actor=actor, space=_space(4, 2, "cosine"),
        )
    else:
        right = await _dense_resource(
            env, kb=kb, doc=docs[1], actor=actor, space=_space(4, 1, "l2"),
        )
    version = await _create(env, kb, left.vector_space)
    with pytest.raises(IncompatibleVectorSpace):
        await IndexVersionService(env.factory).bind(
            version.index_version_id, [right.object_id],
        )


@pytest.mark.asyncio
async def test_06_unsealed_and_unregistered_resources_rejected(env):
    actor, _, kb, docs = await _knowledge_base(env)
    staged = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(), state="staged",
    )
    version = await _create(env, kb, staged.vector_space)
    service = IndexVersionService(env.factory)
    with pytest.raises(UnsealedDenseResource):
        await service.bind(version.index_version_id, [staged.object_id])
    with pytest.raises(UnregisteredDenseResource):
        await service.bind(version.index_version_id, [uuid4()])


@pytest.mark.asyncio
async def test_07_unvalidated_version_cannot_switch(env):
    actor, _, kb, docs = await _knowledge_base(env)
    item = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    )
    version = await _create(env, kb, item.vector_space)
    with pytest.raises(IndexVersionConflict):
        await IndexVersionService(env.factory).switch(
            version.index_version_id,
            expected_current_version_id=None,
            expected_generation=None,
        )


@pytest.mark.asyncio
async def test_08_atomic_switch_changes_current_pointer(env):
    actor, _, kb, docs = await _knowledge_base(env)
    item = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    )
    version = await _ready(env, kb, item)
    service = IndexVersionService(env.factory)
    current = await service.switch(
        version.index_version_id,
        expected_current_version_id=None,
        expected_generation=None,
    )
    assert current.index_version_id == version.index_version_id
    assert current.generation == version.generation and current.rev == 1
    async with env.factory.begin() as db:
        pointer = await repo.read_current(db, version.scope_id)
        target = await repo.get_version(db, version.index_version_id)
        assert pointer == current and target.state == "current"


@pytest.mark.asyncio
async def test_09_repeating_same_switch_is_idempotent(env):
    actor, _, kb, docs = await _knowledge_base(env)
    item = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    )
    version = await _ready(env, kb, item)
    service = IndexVersionService(env.factory)
    first = await service.switch(
        version.index_version_id,
        expected_current_version_id=None,
        expected_generation=None,
    )
    replay = await service.switch(
        version.index_version_id,
        expected_current_version_id=uuid4(),
        expected_generation=999,
    )
    assert replay == first


@pytest.mark.asyncio
async def test_10_concurrent_switch_has_one_winner_two_sessions(env):
    actor, _, kb, docs = await _knowledge_base(env, 2)
    one = await _dense_resource(env, kb=kb, doc=docs[0], actor=actor, space=_space())
    two = await _dense_resource(env, kb=kb, doc=docs[1], actor=actor, space=_space())
    first = await _ready(env, kb, one)
    second = await _ready(env, kb, two)
    async with env.factory.begin() as db:
        await db.execute(text("""
            CREATE OR REPLACE FUNCTION s76_test_switch_delay() RETURNS trigger
            LANGUAGE plpgsql AS $$ BEGIN PERFORM pg_sleep(0.25); RETURN NEW; END $$
        """))
        await db.execute(text("""
            CREATE TRIGGER s76_test_switch_delay
            BEFORE INSERT OR UPDATE ON v5_index_current_versions
            FOR EACH ROW EXECUTE FUNCTION s76_test_switch_delay()
        """))
    try:
        results = await asyncio.gather(
            IndexVersionService(env.factory).switch(
                first.index_version_id,
                expected_current_version_id=None,
                expected_generation=None,
            ),
            IndexVersionService(env.factory).switch(
                second.index_version_id,
                expected_current_version_id=None,
                expected_generation=None,
            ),
            return_exceptions=True,
        )
    finally:
        async with env.factory.begin() as db:
            await db.execute(text(
                "DROP TRIGGER s76_test_switch_delay ON v5_index_current_versions",
            ))
            await db.execute(text("DROP FUNCTION s76_test_switch_delay()"))
    winners = [item for item in results if isinstance(item, repo.CurrentIndex)]
    conflicts = [item for item in results if isinstance(item, StaleCurrentVersion)]
    assert len(winners) == 1 and len(conflicts) == 1
    async with env.factory.begin() as db:
        row = (await db.execute(text("""
            SELECT p.index_version_id,
                   (SELECT count(*) FROM v5_dense_index_versions
                     WHERE scope_id=p.scope_id AND state='current') AS current_count
              FROM v5_index_current_versions p WHERE p.scope_id=:scope
        """), {"scope": first.scope_id})).mappings().one()
        assert row["index_version_id"] == winners[0].index_version_id
        assert row["current_count"] == 1


@pytest.mark.asyncio
async def test_11_stale_expected_current_is_rejected(env):
    actor, _, kb, docs = await _knowledge_base(env, 2)
    one = await _ready(env, kb, await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    ))
    two = await _ready(env, kb, await _dense_resource(
        env, kb=kb, doc=docs[1], actor=actor, space=_space(),
    ))
    service = IndexVersionService(env.factory)
    await service.switch(
        one.index_version_id,
        expected_current_version_id=None,
        expected_generation=None,
    )
    with pytest.raises(StaleCurrentVersion):
        await service.switch(
            two.index_version_id,
            expected_current_version_id=uuid4(),
            expected_generation=one.generation,
        )
    async with env.factory.begin() as db:
        assert (await repo.read_current(db, one.scope_id)).index_version_id == one.index_version_id


@pytest.mark.asyncio
async def test_12_failure_isolation_history_rollback_and_no_generation_reuse(env):
    actor, _, kb, docs = await _knowledge_base(env, 3)
    first = await _ready(env, kb, await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
    ))
    second_fixture = await _dense_resource(
        env, kb=kb, doc=docs[1], actor=actor, space=_space(),
    )
    service = IndexVersionService(env.factory)
    second = await service.create(
        kb_id=kb, vector_space=second_fixture.vector_space, request_key="second",
    )
    await service.bind(second.index_version_id, [second_fixture.object_id])
    await service.switch(
        first.index_version_id,
        expected_current_version_id=None,
        expected_generation=None,
    )
    async with env.factory.begin() as db:
        await db.execute(text(
            "UPDATE stored_objects SET state='staged' WHERE object_id=:o",
        ), {"o": second_fixture.object_id})
    with pytest.raises(UnsealedDenseResource):
        await service.validate(second.index_version_id)
    async with env.factory.begin() as db:
        assert (await repo.read_current(db, first.scope_id)).index_version_id == first.index_version_id
    async with env.factory.begin() as db:
        await db.execute(text(
            "UPDATE stored_objects SET state='live' WHERE object_id=:o",
        ), {"o": second_fixture.object_id})
    second = await service.validate(second.index_version_id)
    await service.switch(
        second.index_version_id,
        expected_current_version_id=first.index_version_id,
        expected_generation=first.generation,
    )
    restored = await service.rollback(
        first.index_version_id,
        expected_current_version_id=second.index_version_id,
        expected_generation=second.generation,
    )
    assert restored.index_version_id == first.index_version_id
    assert restored.generation == first.generation
    async with env.factory.begin() as db:
        assert await repo.resources_for_version(db, first.index_version_id)
        assert await repo.resources_for_version(db, second.index_version_id)
    third = await _ready(env, kb, await _dense_resource(
        env, kb=kb, doc=docs[2], actor=actor, space=_space(),
    ), key="third")
    assert third.generation > second.generation > first.generation


@pytest.mark.asyncio
async def test_13_current_resolution_dense_filter_and_acl(env):
    actor, outsider, kb, docs = await _knowledge_base(env, 2)
    visible_one = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
        text_value="visible version one",
    )
    hidden = await _dense_resource(
        env, kb=kb, doc=docs[1], actor=actor, space=_space(),
        text_value="hidden document",
    )
    visible_two = await _dense_resource(
        env, kb=kb, doc=docs[0], actor=actor, space=_space(),
        text_value="visible version two",
    )
    service = IndexVersionService(env.factory)
    first = await service.create(
        kb_id=kb, vector_space=visible_one.vector_space, request_key="query-one",
    )
    await service.bind(first.index_version_id, [visible_one.object_id, hidden.object_id])
    first = await service.validate(first.index_version_id)
    second = await _ready(env, kb, visible_two, key="query-two")
    await service.switch(
        first.index_version_id,
        expected_current_version_id=None,
        expected_generation=None,
    )
    before, plans = await _published_query(
        env, scope_id=first.scope_id,
        selection=DenseFilter(kb_id=kb, doc_id=docs[0]),
        actor=actor, resource=visible_one,
    )
    assert before.index_version_id == first.index_version_id
    assert [row.metadata["chunk_id"] for row in before.rows] == [str(visible_one.chunk_id)]
    assert [
        (plan.target.doc_id, plan.target.kb_id) for plan in plans.plans
    ] == [(docs[0], kb)]
    assert all(
        plan.target.scope == visible_one.dense_scope for plan in plans.plans
    )

    await service.switch(
        second.index_version_id,
        expected_current_version_id=first.index_version_id,
        expected_generation=first.generation,
    )
    after, _ = await _published_query(
        env, scope_id=first.scope_id,
        selection=DenseFilter(kb_id=kb, doc_id=docs[0]),
        actor=actor, resource=visible_two,
    )
    assert after.index_version_id == second.index_version_id
    assert [row.metadata["chunk_id"] for row in after.rows] == [str(visible_two.chunk_id)]

    denied, denied_plans = await _published_query(
        env, scope_id=first.scope_id,
        selection=DenseFilter(kb_id=kb), actor=outsider,
        resource=visible_two,
    )
    assert denied.rows == () and denied_plans.plans == []
    with pytest.raises(InvalidIndexVersion):
        PublishedDenseQuery._selection(DenseFilter(scope=visible_two.dense_scope))
    await service.rollback(
        first.index_version_id,
        expected_current_version_id=second.index_version_id,
        expected_generation=second.generation,
    )
    rolled_back, _ = await _published_query(
        env, scope_id=first.scope_id,
        selection=DenseFilter(kb_id=kb, doc_id=docs[0]),
        actor=actor, resource=visible_one,
    )
    assert rolled_back.index_version_id == first.index_version_id
    assert rolled_back.rows[0].metadata["chunk_id"] == str(visible_one.chunk_id)

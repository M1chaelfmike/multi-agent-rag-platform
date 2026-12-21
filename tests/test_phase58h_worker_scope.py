"""0045 integration on a disposable managed PG17 fixture, never a development DB."""
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import URL, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.services.index_versions import IndexVersionService


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("CDP_58H_ISOLATED") != "1", reason="requires isolated PG17")
async def test_worker_binding_scope_and_publication():
    from scripts.p3_run_worker import _worker_factory
    from tests.test_s7_6_index_versions import _dense_resource, _knowledge_base, _space

    worker, factory = await _worker_factory()
    seed = create_async_engine(URL.create(
        "postgresql+asyncpg", username="cdp_v5_bootstrap", password=os.environ["V5_PG_PASSWORD"],
        host="cdp-v5-dev-postgres-1", database="cdp_v5_dev",
    ))
    try:
        for engine, role in ((worker, "cdp_v5_worker"), (seed, "cdp_v5_bootstrap")):
            async with engine.connect() as conn:
                assert await conn.scalar(text("""
                    SELECT current_setting('cdp.isolated', true)='phase58h'
                       AND current_user=:role AND session_user=current_user
                       AND current_setting('server_version_num')::int/10000=17
                       AND version_num='20261220_0045' FROM alembic_version
                """), {"role": role})
        env = SimpleNamespace(factory=async_sessionmaker(seed, expire_on_commit=False))
        actor, _, kb, docs = await _knowledge_base(env)
        resource = await _dense_resource(env, kb=kb, doc=docs[0], actor=actor, space=_space())
        service = IndexVersionService(factory)
        version = await service.create(kb_id=kb, vector_space=resource.vector_space, request_key=uuid4().hex)
        target = version.index_version_id
        with pytest.raises(IntegrityError, match="outside the document KB links") as denied:
            async with factory.begin() as db:
                await db.execute(text("""
                    INSERT INTO v5_index_version_resources(index_version_id,kb_id,doc_id)
                    VALUES(:version,:kb,:doc)
                """), {"version": target, "kb": uuid4(), "doc": docs[0]})
        assert denied.value.orig.sqlstate == "23514"
        bound = await service.bind(target, [resource.object_id])
        assert len(bound) == 1 and bound[0].doc_id == docs[0]
        assert await service.bind(target, [resource.object_id]) == bound
        assert (await service.validate(target)).state == "ready"
        for _ in range(2):
            pointer = await service.switch(target, expected_current_version_id=None, expected_generation=None)
            assert pointer.index_version_id == target
    finally:
        await seed.dispose()
        await worker.dispose()

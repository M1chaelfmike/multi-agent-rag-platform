"""Run against an empty, disposable PostgreSQL database named cdp_identity_lock_test."""
import asyncio
import os
import secrets

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.models.identity import IdentitySession, LocalCredential, Principal, UserAccount
from app.repositories.identity import IdentityRepository
from app.services.authentication import _digest, authenticate
from app.services.private_assets import Assets, Unauthorized


@pytest.mark.asyncio
async def test_parallel_reads_and_revocation():
    url = os.getenv("CDP_IDENTITY_LOCK_TEST_URL")
    if not url:
        pytest.skip("Requires a disposable PostgreSQL database")
    assert make_url(url).database == "cdp_identity_lock_test"
    engine = create_async_engine(url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    token = secrets.token_urlsafe(32)
    try:
        async with engine.begin() as conn:
            for table in (Principal, UserAccount, LocalCredential, IdentitySession):
                await conn.run_sync(table.__table__.create)
        async with sessions.begin() as db:
            repo = IdentityRepository(db)
            owner = await repo.provision_user("local", "reader", "Reader", "USER")
            await repo.issue(await db.get(Principal, owner), _digest(token), None)
            assert await db.scalar(text("SELECT expiry > now() + interval '100 years' FROM identity_sessions"))
        async with sessions() as db:
            actor = await authenticate(db, token)
        assert actor is not None

        async def read():
            async with sessions() as db:
                assert await authenticate(db, token) == actor
                api = Assets(db, actor, token, None)
                async with api.transaction(share_identity=True):
                    assert await db.scalar(text("SELECT 1")) == 1
                await api.handoff(lambda: asyncio.sleep(0))

        async with sessions() as db:
            api = Assets(db, actor, token, None)
            async with api.transaction(share_identity=True):
                await asyncio.wait_for(asyncio.gather(*(read() for _ in range(6))), 3)
                async with sessions.begin() as writer:
                    await writer.execute(text("SET LOCAL lock_timeout = '200ms'"))
                    with pytest.raises(DBAPIError) as error:
                        await IdentityRepository(writer).resolve(_digest(token))
                    assert error.value.orig.sqlstate == "55P03"

            async with sessions.begin() as writer:
                repo = IdentityRepository(writer)
                principal, _ = await repo.resolve(_digest(token))
                await repo.issue(principal, _digest(secrets.token_urlsafe(32)), 900)
                await repo.rotate(principal)
            assert await authenticate(db, token) is None
            async with sessions.begin() as cleanup:
                await IdentityRepository(cleanup).prune()
                assert await cleanup.scalar(text("SELECT count(*) FROM identity_sessions")) == 1
                assert await cleanup.scalar(text("SELECT expiry < now() + interval '1 hour' FROM identity_sessions"))
            with pytest.raises(Unauthorized):
                await api.handoff(lambda: asyncio.sleep(0))
    finally:
        await engine.dispose()


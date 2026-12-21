"""Real PostgreSQL and in-process HTTPS tests, opt in only on an approved isolated DB."""
import asyncio
import inspect
import json
from functools import wraps
from hashlib import sha256
import logging
import os
from pathlib import Path
import secrets
from uuid import uuid4

from fastapi import FastAPI
import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import event, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import authentication as api, model_management
from app.api.infrastructure_runtime import dependencies, needs_providers, InfrastructureRuntimeMiddleware
from app.db import bootstrap_runtime as runtime, bootstrap_v5 as v5
from app.db.bootstrap_store import BootstrapStore, Candidate
from app.repositories.identity import IdentityRepository
from app.services import authentication as service

ORIGIN = "https://identity.test"
HEADERS = {"Origin": ORIGIN, "X-CDP-CSRF": "1"}
LOGIN = "/api/v1/auth/login"
ME = "/api/v1/auth/me"
LOGOUT = "/api/v1/auth/logout"
ADMIN = "/api/v1/models/admin/session"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE")
        if database != v5.VALIDATION_DB and not (
            database and database.startswith("cdp_v5_confidential_")
        ):
            pytest.skip("Requires explicit isolated database opt-in")

        async def execute():
            isolated = os.getenv("CDP_S72_TEST_CREDENTIALS")
            port = int(os.getenv("CDP_S12_TEST_PORT", "25434"))
            if isolated:
                password = json.loads(Path(isolated).read_text(encoding="utf8"))["app"]
                candidate = Candidate(host="127.0.0.1", port=port, database=database,
                                      username=v5.V5_APP, password=SecretStr(password), ssl_mode="disable")
            else:
                source = BootstrapStore(Path(".v5-dev-data"))
                target, password = source.load()
                target.require_role(v5.V5_APP)
                candidate = Candidate(**target.model_dump(exclude={"database", "port"}),
                                      database=database, port=port,
                                      password=password)
            if test.__module__.endswith(("test_v5_versions", "test_v5_processing", "test_v5_knowledge",
                                         "test_v5_authorization", "test_v5_knowledge_completion")):
                # Reuse bounded application connections while keeping simultaneous transactions independent.
                from sqlalchemy.ext.asyncio import create_async_engine
                engine = create_async_engine("postgresql+asyncpg://", pool_size=6, max_overflow=0, pool_timeout=4,
                    hide_parameters=True, async_creator=lambda: runtime.postgres.connect(
                        candidate.target, candidate.password, command_timeout=12))
            else:
                engine = runtime._temporary(candidate)

            @event.listens_for(engine.sync_engine, "connect")
            def timeouts(connection, _):
                async def check_target(raw):
                    identity = await raw.fetchrow("""
                        SELECT current_database(), current_user, session_user,
                               EXISTS(SELECT FROM pg_database WHERE datname='cdp_v5_dev')
                    """)
                    assert tuple(identity)[:3] == (database, v5.V5_APP, v5.V5_APP)
                    assert not isolated or not identity[3]
                    await raw.execute("SET lock_timeout='3s'; SET statement_timeout='10s'")

                connection.run_async(check_target)

            try:
                async with engine.connect() as conn:
                    head = runtime.postgres.schema_contract()[0]
                    if database == v5.VALIDATION_DB:
                        check = await runtime.postgres.inspect_connection(conn, validation=True)
                        assert check.state == "DATABASE_READY" and check.revision == head
                    else:
                        assert await conn.scalar(text(
                            "SELECT version_num FROM alembic_version"
                        )) == head
                        assert await v5.permissions(
                            conn,
                            chunk_foundation=True,
                            index_versions=True,
                            user_admin=True,
                            knowledge_completion=True,
                            document_management=True,
                            confidential_view=True,
                        )
                factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
                await test(factory, *args, **kwargs)
            finally:
                await engine.dispose()
        asyncio.run(asyncio.wait_for(execute(), 28))
    signature = inspect.signature(test)
    run.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])
    return run


async def account(factory):
    name, password = uuid4().hex, SecretStr(secrets.token_urlsafe())
    async with factory() as db:
        uid = await service.manage(db, "create", name, password)
    return name, password, uid


async def call(factory, method, *args, **kwargs):
    async with factory() as db:
        return await method(db, *args, **kwargs)


def client(factory):
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1")
    app.include_router(model_management.router, prefix="/api/v1")
    app.add_middleware(InfrastructureRuntimeMiddleware)

    async def isolated():
        async with factory() as db:
            yield db

    app.dependency_overrides[api.get_db_session] = isolated
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN)


@pytest.fixture
def management_store(monkeypatch, tmp_path):
    store = BootstrapStore(tmp_path)
    monkeypatch.setenv("CDP_DATABASE_BOOTSTRAP", "1")
    monkeypatch.setattr(runtime, "bootstrap_store", lambda: store)
    return store


def test_route_contract():
    for method, route in (("POST", LOGIN), ("GET", ME), ("POST", LOGOUT)):
        assert dependencies(method, route) == () and not needs_providers(route)
    assert dependencies("POST", "/api/v1/auth/unknown") is None
    assert not api.LoginWindow().admit("local", 0)


@integration
async def test_database_constraints_and_roles(factory):
    name, password, uid = await account(factory)
    with pytest.raises(ValueError):
        await call(factory, service.manage, "create", name, password)
    async with factory() as db:
        verifier = await IdentityRepository(db).verifier(uid)
        assert len(verifier) == 49
        assert bool(password.get_secret_value().encode() not in verifier)
        assert not await db.scalar(text("SELECT has_schema_privilege('public','CREATE') OR "
                                        "has_database_privilege(current_database(),'CREATE,TEMP') OR "
                                        "has_table_privilege('alembic_version','UPDATE,INSERT,DELETE')"))
        assert await db.scalar(text("SELECT count(*) FROM principals WHERE kind='service' AND issuer='internal' AND subject='identity-operator'")) == 1
        await db.rollback()
        for stmt, code in [
            ("UPDATE principals SET subject='bad'", "42501"),
            ("UPDATE identity_sessions SET epoch=0", "42501"),
            ("DELETE FROM identity_audit_events", "42501"),
            ("UPDATE principals SET auth_epoch=-1", "23514"),
            ("UPDATE principals SET status='other'", "23514"),
            ("INSERT INTO principals VALUES(gen_random_uuid(),' ', 'x','user','active',0)", "23514"),
            ("INSERT INTO principals VALUES(gen_random_uuid(),'x','x','admin','active',0)", "23514"),
            ("INSERT INTO identity_sessions VALUES(gen_random_uuid(),gen_random_uuid(),"
             "decode(repeat('ff',32),'hex'),0,now(),NULL)", "23503"),
            ("INSERT INTO identity_sessions SELECT gen_random_uuid(),principal_id,'a',0,now(),NULL "
             "FROM principals LIMIT 1", "23514"),
        ]:
            with pytest.raises(DBAPIError) as error:
                async with db.begin():
                    await db.execute(text(stmt))
            assert error.value.orig.sqlstate == code


@integration
async def test_expiry_epoch_revocation_and_prune(factory):
    name, password, uid = await account(factory)
    expired, stale, revoked = (secrets.token_urlsafe(32) for _ in range(3))
    async with factory.begin() as db:
        for value, epoch, seconds, revoke in [(expired, 0, -1, False), (stale, 2, 60, False), (revoked, 0, 60, True)]:
            await db.execute(text("""INSERT INTO identity_sessions VALUES
                (gen_random_uuid(),:uid,:digest,:epoch,clock_timestamp()+:ttl * interval '1 second',
                CASE WHEN :revoked THEN clock_timestamp() END)"""),
                dict(uid=uid, digest=sha256(value.encode()).digest(), epoch=epoch, ttl=seconds, revoked=revoke))
    async with client(factory) as http:
        for value in [expired, stale, revoked, "invalid", secrets.token_urlsafe(32)]:
            assert (await http.get(ME, headers={"cookie": f"{api.COOKIE}={value}"})).status_code == 401
    async with factory.begin() as db:
        await IdentityRepository(db).prune()
        assert await db.scalar(text("SELECT count(*) FROM identity_sessions WHERE user_id=:id"), {"id": uid}) == 2
    issued = await call(factory, service.login, name, password, 60)
    await call(factory, service.manage, "password", name, SecretStr(secrets.token_urlsafe()))
    assert await call(factory, service.authenticate, issued.get_secret_value()) is None
    assert await call(factory, service.login, name, password, 60) is None

@integration
async def test_api_security_and_management_isolation(factory, monkeypatch, caplog, management_store):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(api, "_window", api.LoginWindow())
    monkeypatch.setenv("CDP_MODEL_ADMIN_ID", "test-operator")
    admin = secrets.token_urlsafe(36)
    monkeypatch.setenv("CDP_MODEL_ADMIN_TOKEN", admin)
    name, password, uid = await account(factory)
    other, second, other_id = await account(factory)
    data = {"subject": name, "password": password.get_secret_value()}
    spoof = {"X-Principal-Id": str(other_id), "X-Role": "admin", "X-Owner-Id": str(other_id)}
    async with client(factory) as http:
        assert (await http.get(ME, headers=spoof)).status_code == 401
        bearer = {"Authorization": "Bearer " + admin}
        assert (await http.get(ADMIN, headers=bearer)).json()["authenticated"]
        assert (await http.get(ME, headers=bearer)).status_code == 401
        assert (await http.post(LOGIN, json=data)).status_code == 403
        assert (await http.post(LOGIN, json=data, headers={"Origin": ORIGIN})).status_code == 403
        assert (await http.post(LOGIN, json=data, headers={**HEADERS, "Origin": "https://evil.test"})).status_code == 403
        assert (await http.post(LOGIN.replace("/api", "http://identity.test/api"), json=data,
                                headers=HEADERS)).status_code == 403
        errors = []
        for invalid in [{**data, "role": "admin"}, {**data, "password": second.get_secret_value()},
                        {**data, "subject": uuid4().hex}, {**data, "password": [data["password"]]}]:
            failure = await http.post(LOGIN, json=invalid, headers=HEADERS)
            assert failure.status_code == 401 and "set-cookie" not in failure.headers
            errors.append(failure.text)
        assert len(set(errors)) == 1
        response = await http.post(LOGIN, json=data, headers=HEADERS)
        assert response.status_code == 204 and not response.content and response.headers["cache-control"] == "no-store"
        cookie = response.headers["set-cookie"].lower()
        for flag in ["secure", "httponly", "samesite=strict", "path=/", "max-age=900"]:
            assert bool(flag in cookie)
        assert bool("domain=" not in cookie)
        token = http.cookies[api.COOKIE]
        assert bool(service.TOKEN.fullmatch(token))
        async with factory() as db:
            saved = await db.scalar(text("SELECT token_digest FROM identity_sessions WHERE user_id=:id"), {"id": uid})
            assert bool(saved == sha256(token.encode()).digest())
        me = await http.get(ME + "?owner_id=" + str(other_id), headers=spoof)
        assert me.json() == {"principal_id": str(uid)}
        assert not (await http.get(ADMIN, headers=spoof)).json()["authenticated"]
        assert not (await http.get(ADMIN, headers={"Authorization": "Bearer " + token})).json()["authenticated"]
        assert (await http.post(LOGOUT)).status_code == 403
        assert (await http.get(ME)).status_code == 200
        logged_out = await http.post(LOGOUT, headers=HEADERS)
        assert logged_out.status_code == 204 and api.COOKIE not in http.cookies
        assert (await http.get(ME, headers={"Cookie": f"{api.COOKIE}={token}"})).status_code == 401
        assert (await http.post(LOGIN, json={"subject": other, "password": second.get_secret_value()},
                                headers=HEADERS)).status_code == 204
        assert (await http.get(ME)).json() == {"principal_id": str(other_id)}
        await call(factory, service.manage, "disable", other)
        assert (await http.get(ME)).status_code == 401
        denied = await http.post(LOGIN, json={"subject": other, "password": second.get_secret_value()}, headers=HEADERS)
        assert denied.text == errors[0] and denied.status_code == 401
        for secret in (token, password.get_secret_value(), second.get_secret_value(), admin):
            assert bool(secret not in caplog.text + "".join(errors) + me.text)


@integration
async def test_cookie_domains_and_service_identity(factory, monkeypatch, management_store):
    monkeypatch.setattr(api, "_window", api.LoginWindow())
    monkeypatch.setenv("CDP_MODEL_ADMIN_ID", "test-operator")
    admin = secrets.token_urlsafe(36)
    monkeypatch.setenv("CDP_MODEL_ADMIN_TOKEN", admin)
    name, password, uid = await account(factory)
    async with client(factory) as http:
        same_site = {"Sec-Fetch-Site": "same-origin"}
        result = await http.post(ADMIN, json={"token": admin}, headers=same_site)
        assert result.status_code == 200 and model_management.ADMIN_SESSION_COOKIE in http.cookies
        with management_store.admin_sessions() as entries:
            assert len(entries) == 1
            assert bool(http.cookies[model_management.ADMIN_SESSION_COOKIE] not in str(entries))
            assert bool(admin not in str(entries))
        assert (await http.get(ADMIN)).json()["authenticated"]
        assert (await http.get(ME)).status_code == 401
        assert (await http.post(LOGIN, json={"subject": "identity-operator", "password": admin},
                                headers=HEADERS)).status_code == 401
        result = await http.post(LOGIN, json={"subject": name, "password": password.get_secret_value()},
                                 headers=HEADERS)
        assert result.status_code == 204
        assert (await http.get(ME)).json() == {"principal_id": str(uid)}
        assert (await http.delete(ADMIN, headers=same_site)).is_success
        assert not (await http.get(ADMIN)).json()["authenticated"]
        assert (await http.get(ME)).status_code == 200
        assert (await http.post(LOGOUT, headers=HEADERS)).status_code == 204


@integration
async def test_rate_limit(factory, monkeypatch):
    monkeypatch.setattr(api, "_window", api.LoginWindow())
    async with client(factory) as http:
        for i in range(11):
            result = await http.post(LOGIN, json={}, headers={**HEADERS, "X-Forwarded-For": str(i)})
            assert result.status_code == (401 if i < 10 else 429)


@integration
async def test_tx7_concurrent_rotation_logout_and_disable(factory):
    name, password, uid = await account(factory)

    async def sign_in():
        return await call(factory, service.login, name, password, 60)

    async def check(secret, logout=False):
        return await call(factory, service.authenticate, secret.get_secret_value(), logout=logout)

    issued = await asyncio.gather(sign_in(), sign_in())
    assert bool(issued[0] != issued[1])
    active = [token for token in issued if await check(token)]
    assert len(active) == 1
    outcomes = await asyncio.gather(check(active[0], True), check(active[0], True))
    assert sum(result is not None for result in outcomes) == 1
    assert await check(active[0]) is None
    current = await sign_in()
    raced, _, _ = await asyncio.gather(sign_in(), check(current, True),
                                      call(factory, service.manage, "disable", name))
    if raced:
        assert await check(raced) is None
    assert await check(current) is None and await sign_in() is None
    async with factory() as db:
        assert not await db.scalar(text("SELECT count(*) FROM identity_sessions "
                                        "WHERE user_id=:id AND revoked_at IS NULL"), {"id": uid})


@integration
async def test_waiting_request_rechecks_committed_revocation(factory):
    name, password, uid = await account(factory)
    issued = await call(factory, service.login, name, password, 60)
    async with factory.begin() as writer:
        repo = IdentityRepository(writer)
        actor = await repo.lock(service.Principal.principal_id == uid)
        await repo.rotate(actor)
        await repo.audit(uid, "logout", "revoke")
        pending = asyncio.create_task(call(factory, service.authenticate, issued.get_secret_value()))
        for _ in range(100):
            blocked = await writer.scalar(text("""
                SELECT EXISTS (SELECT FROM pg_locks WHERE NOT granted
                    AND pg_backend_pid()=ANY(pg_blocking_pids(pid)))"""))
            if blocked:
                break
            await asyncio.sleep(.02)
        assert blocked and not pending.done()
    assert await asyncio.wait_for(pending, 5) is None


@integration
async def test_audit_failure_rolls_back_rotation(factory, monkeypatch):
    name, password, _ = await account(factory)
    issued = await call(factory, service.login, name, password, 60)

    async def fail(*args):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(IdentityRepository, "audit", fail)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await call(factory, service.manage, "disable", name)
    assert await call(factory, service.authenticate, issued.get_secret_value())

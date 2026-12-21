"""Directional user/admin tests against the isolated V5 PostgreSQL database."""
import asyncio
from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import secrets
from uuid import UUID, uuid4

from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import event, func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import authentication as authentication_api
from app.api import knowledge as knowledge_api
from app.api import private_assets as private_assets_api
from app.api import users as users_api
from app.api.infrastructure_runtime import dependencies
from app.db import bootstrap_runtime as runtime
from app.db import bootstrap_v5 as v5
from app.db.bootstrap_store import BootstrapStore, Candidate
from app.models.identity import Principal, UserAccount
from app.models.knowledge import Grant, KBDocument as Doc, KnowledgeBase as KB
from app.repositories.identity import IdentityRepository
from app.schemas.user_admin import (
    ChangePassword,
    CreateUser,
    ResetPassword,
    UpdateStatus,
    UpdateUser,
)
from app.services import authentication as authentication
from app.services import user_admin
from app.services.authorization import ResourcePredicates
from app.services.user_admin import UserAdminError
from app.services.user_display import DELETED_ACCOUNT_LABEL, resolve_account_display
from tests.test_v5_assets import store  # noqa: F401 - pytest fixture
from tests.test_v5_identity import HEADERS, LOGIN, call, client

USERS = "/api/v1/users"
SESSION = "/api/v1/auth/session"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE")
        if database != v5.VALIDATION_DB and not (
            database and database.startswith("cdp_v5_confidential_")
        ):
            pytest.skip("Requires explicit isolated database opt-in")

        async def execute():
            credentials = (
                os.getenv("CDP_USER_ADMIN_TEST_CREDENTIALS")
                or os.getenv("CDP_S72_TEST_CREDENTIALS")
            )
            if credentials:
                password = json.loads(Path(credentials).read_text(encoding="utf8"))["app"]
            else:
                source = BootstrapStore(Path(".v5-dev-data"))
                target, password = source.load()
                target.require_role(v5.V5_APP)
            port = int(os.getenv("CDP_USER_ADMIN_TEST_PORT", "25434"))
            os.environ.setdefault("CDP_SETUP_DATABASE_TARGETS", f"127.0.0.1:{port}")
            os.environ.setdefault("CDP_SETUP_DATABASE_NETWORKS", "127.0.0.1/32")
            candidate = Candidate(
                host="127.0.0.1",
                port=port,
                database=database,
                username=v5.V5_APP,
                password=password,
                ssl_mode="disable",
            )
            engine = runtime._temporary(candidate)

            @event.listens_for(engine.sync_engine, "connect")
            def timeouts(connection, _):
                async def check_target(raw):
                    identity = await raw.fetchrow("""
                        SELECT current_database(), current_user, session_user
                    """)
                    assert tuple(identity) == (
                        database, v5.V5_APP, v5.V5_APP,
                    )
                    await raw.execute("SET lock_timeout='3s'; SET statement_timeout='10s'")

                connection.run_async(check_target)

            try:
                async with engine.connect() as connection:
                    head = runtime.postgres.schema_contract()[0]
                    if database == v5.VALIDATION_DB:
                        check = await runtime.postgres.inspect_connection(connection, validation=True)
                        assert check.state == "DATABASE_READY"
                        assert check.revision == head
                    else:
                        assert await connection.scalar(text(
                            "SELECT version_num FROM alembic_version"
                        )) == head
                        assert await v5.permissions(
                            connection,
                            chunk_foundation=True,
                            index_versions=True,
                            user_admin=True,
                            knowledge_completion=True,
                            document_management=True,
                            confidential_view=True,
                        )
                factory = async_sessionmaker(
                    engine, expire_on_commit=False, autoflush=False
                )
                authentication_api._window = authentication_api.LoginWindow()
                await test(factory, *args, **kwargs)
            finally:
                await engine.dispose()

        asyncio.run(asyncio.wait_for(execute(), 28))

    signature = inspect.signature(test)
    run.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[1:]
    )
    return run


def password():
    return SecretStr("A1!" + secrets.token_urlsafe(24))


def employee_id(prefix):
    return prefix + uuid4().hex[:20]


async def ensure_super_admin(factory):
    known = password()
    async with factory() as db:
        row = (await db.execute(
            select(Principal, UserAccount)
            .join(UserAccount, UserAccount.user_id == Principal.principal_id)
            .where(UserAccount.role == authentication.ROLE_SUPER_ADMIN)
        )).one_or_none()
    if row is None:
        try:
            await call(
                factory,
                user_admin.initialize_super_admin,
                employee_id("super"),
                "Super Administrator",
                password(),
            )
        except UserAdminError as error:
            if error.code != "SUPER_ADMIN_ALREADY_EXISTS":
                raise
        async with factory() as db:
            row = (await db.execute(
                select(Principal, UserAccount)
                .join(UserAccount, UserAccount.user_id == Principal.principal_id)
                .where(UserAccount.role == authentication.ROLE_SUPER_ADMIN)
            )).one_or_none()
    assert row is not None
    principal, user = row
    verifier = await authentication.password_verifier(known)
    async with factory.begin() as db:
        repo = IdentityRepository(db)
        locked = await repo.lock(Principal.principal_id == principal.principal_id)
        await repo.set_verifier(principal.principal_id, verifier)
        await repo.rotate(locked)
    return principal.principal_id, principal.subject, known


async def context_for(factory, user_id):
    async with factory() as db:
        principal = await db.get(Principal, user_id)
        user = await db.get(UserAccount, user_id)
        assert principal is not None and user is not None
        return authentication.PrincipalContext(
            principal.principal_id,
            principal.auth_epoch,
            user.role,
            principal.subject,
            user.name,
        )


async def create_account(factory, actor_id, prefix="user", role="USER", name=None):
    secret = password()
    payload = CreateUser(
        employee_id=employee_id(prefix),
        name=name or (prefix + " display"),
        role=role,
        password=secret,
        password_confirm=secret,
    )
    actor = await context_for(factory, actor_id)
    async with factory() as db:
        view = await user_admin.create_user(db, actor, payload)
    return view, secret


@asynccontextmanager
async def signed_in(factory, identifier, secret):
    async with client(factory) as http:
        http._transport.app.include_router(users_api.router, prefix="/api/v1")
        http.headers.update(HEADERS)
        response = await http.post(
            LOGIN,
            json={"employee_id": identifier, "password": secret.get_secret_value()},
        )
        assert response.status_code == 204, response.text
        yield http


def test_validation_rejects_immutable_identity_and_super_role():
    with pytest.raises(ValidationError):
        UpdateUser(employee_id="changed")
    secret = password()
    with pytest.raises(ValidationError):
        CreateUser(
            employee_id="user001",
            name="User",
            role="SUPER_ADMIN",
            password=secret,
            password_confirm=secret,
        )


def test_user_routes_are_admitted_without_external_providers():
    assert dependencies("GET", "/api/v1/users") == ()
    assert dependencies("POST", "/api/v1/users") == ()
    assert dependencies("PATCH", "/api/v1/users/00000000-0000-0000-0000-000000000000") == ()
    assert dependencies("POST", "/api/v1/users/me/password") == ()
    assert dependencies("POST", "/api/v1/users/00000000-0000-0000-0000-000000000000/reset-password") == ()


@integration
async def test_super_admin_concurrent_initialization_is_unique(factory):
    async with factory() as db:
        before = await db.scalar(text(
            "SELECT count(*) FROM user_accounts WHERE role='SUPER_ADMIN'"
        ))

    async def init():
        async with factory() as db:
            return await user_admin.initialize_super_admin(
                db, employee_id("race-super-"), "Concurrent Super", password()
            )

    outcomes = await asyncio.gather(*(init() for _ in range(3)), return_exceptions=True)
    successes = [item for item in outcomes if not isinstance(item, Exception)]
    failures = [item for item in outcomes if isinstance(item, UserAdminError)]
    async with factory() as db:
        after = await db.scalar(text(
            "SELECT count(*) FROM user_accounts WHERE role='SUPER_ADMIN'"
        ))
    assert after == 1
    if before == 0:
        assert len(successes) == 1 and len(failures) == 2
    else:
        assert len(successes) == 0 and len(failures) == 3
    assert all(error.code == "SUPER_ADMIN_ALREADY_EXISTS" for error in failures)


@integration
async def test_login_errors_and_disable_delete_revocation(factory):
    super_id, _, _ = await ensure_super_admin(factory)
    user, secret = await create_account(factory, super_id, "login")
    async with signed_in(factory, user.employee_id, secret) as http:
        session = await http.get(
            SESSION,
            headers={"X-Role": "ADMIN", "X-User-Id": str(super_id)},
        )
        assert session.status_code == 200
        assert session.json()["role"] == "USER"
        assert session.json()["employee_id"] == user.employee_id
        before = await http.get(SESSION)
        assert before.status_code == 200
        async with factory() as db:
            assert await db.scalar(select(UserAccount.last_login_at).where(
                UserAccount.user_id == user.user_id
            )) is not None
        super_context = await context_for(factory, super_id)
        async with factory() as db:
            await user_admin.update_status(
                db, super_context, user.user_id, UpdateStatus(status="DISABLED")
            )
        assert (await http.get(SESSION)).status_code == 401

    async with client(factory) as anonymous:
        anonymous.headers.update(HEADERS)
        missing = await anonymous.post(
            LOGIN, json={"employee_id": employee_id("missing"), "password": secret.get_secret_value()}
        )
        wrong = await anonymous.post(
            LOGIN, json={"employee_id": user.employee_id, "password": "Incorrect-password-123"}
        )
        disabled = await anonymous.post(
            LOGIN, json={"employee_id": user.employee_id, "password": secret.get_secret_value()}
        )
        spoof = await anonymous.post(
            LOGIN,
            json={
                "employee_id": user.employee_id,
                "password": secret.get_secret_value(),
                "role": "ADMIN",
            },
        )
        assert {missing.status_code, wrong.status_code, disabled.status_code, spoof.status_code} == {401}
        assert missing.content == wrong.content == disabled.content == spoof.content

    super_context = await context_for(factory, super_id)
    async with factory() as db:
        await user_admin.update_status(
            db, super_context, user.user_id, UpdateStatus(status="ACTIVE")
        )
    async with signed_in(factory, user.employee_id, secret) as http:
        async with factory() as db:
            await user_admin.delete_user(db, super_context, user.user_id)
        assert (await http.get(SESSION)).status_code == 401
    async with client(factory) as anonymous:
        anonymous.headers.update(HEADERS)
        deleted = await anonymous.post(
            LOGIN, json={"employee_id": user.employee_id, "password": secret.get_secret_value()}
        )
        assert deleted.status_code == 401 and deleted.content == missing.content


@integration
async def test_role_change_reset_and_self_password_revoke_sessions(factory):
    super_id, _, _ = await ensure_super_admin(factory)
    user, original = await create_account(factory, super_id, "session")
    super_context = await context_for(factory, super_id)

    async with signed_in(factory, user.employee_id, original) as http:
        assert (await http.get(SESSION)).json()["role"] == "USER"
        async with factory() as db:
            changed = await user_admin.update_user(
                db, super_context, user.user_id, UpdateUser(role="ADMIN")
            )
        assert changed.role == "ADMIN"
        assert (await http.get(SESSION)).status_code == 401

    async with signed_in(factory, user.employee_id, original) as http:
        assert (await http.get(SESSION)).json()["role"] == "ADMIN"
        reset = password()
        async with factory() as db:
            await user_admin.reset_password(
                db,
                super_context,
                user.user_id,
                ResetPassword(new_password=reset, new_password_confirm=reset),
            )
        assert (await http.get(SESSION)).status_code == 401

    async with client(factory) as anonymous:
        anonymous.headers.update(HEADERS)
        old_login = await anonymous.post(
            LOGIN, json={"employee_id": user.employee_id, "password": original.get_secret_value()}
        )
        assert old_login.status_code == 401

    async with signed_in(factory, user.employee_id, reset) as http:
        next_password = password()
        wrong = await http.post(
            "/api/v1/users/me/password",
            json={
                "current_password": "Wrong-current-password-1",
                "new_password": next_password.get_secret_value(),
                "new_password_confirm": next_password.get_secret_value(),
            },
        )
        assert wrong.status_code == 400 and wrong.json()["detail"] == "CURRENT_PASSWORD_INVALID"
        changed = await http.post(
            "/api/v1/users/me/password",
            json={
                "current_password": reset.get_secret_value(),
                "new_password": next_password.get_secret_value(),
                "new_password_confirm": next_password.get_secret_value(),
            },
        )
        assert changed.status_code == 204
        assert (await http.get(SESSION)).status_code == 401

    async with client(factory) as anonymous:
        anonymous.headers.update(HEADERS)
        assert (await anonymous.post(
            LOGIN, json={"employee_id": user.employee_id, "password": reset.get_secret_value()}
        )).status_code == 401
        assert (await anonymous.post(
            LOGIN, json={"employee_id": user.employee_id, "password": next_password.get_secret_value()}
        )).status_code == 204


@integration
async def test_admin_api_scope_self_protection_and_filters(factory):
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    async with signed_in(factory, super_employee, super_password) as super_http:
        admin_password = password()
        admin_employee = employee_id("admin")
        created = await super_http.post(
            USERS,
            json={
                "employee_id": admin_employee,
                "name": "Second Administrator",
                "role": "ADMIN",
                "password": admin_password.get_secret_value(),
                "password_confirm": admin_password.get_secret_value(),
            },
        )
        assert created.status_code == 201, created.text
        admin = created.json()

        forbidden_super_password = password()
        rejected_super = await super_http.post(
            USERS,
            json={
                "employee_id": employee_id("forbidden"),
                "name": "Forbidden",
                "role": "SUPER_ADMIN",
                "password": forbidden_super_password.get_secret_value(),
                "password_confirm": forbidden_super_password.get_secret_value(),
            },
        )
        assert rejected_super.status_code == 400
        assert rejected_super.json()["detail"] == "INVALID_REQUEST"
        assert (await super_http.patch(
            f"{USERS}/{super_id}", json={"name": "Changed by self"}
        )).status_code == 403
        assert (await super_http.put(
            f"{USERS}/{super_id}/status", json={"status": "DISABLED"}
        )).status_code == 403
        assert (await super_http.delete(f"{USERS}/{super_id}")).status_code == 403
        own_reset = password()
        assert (await super_http.post(
            f"{USERS}/{super_id}/reset-password",
            json={
                "new_password": own_reset.get_secret_value(),
                "new_password_confirm": own_reset.get_secret_value(),
            },
        )).status_code == 403

    async with signed_in(factory, admin_employee, admin_password) as admin_http:
        user_password = password()
        user_employee = employee_id("managed")
        created_user = await admin_http.post(
            USERS,
            json={
                "employee_id": user_employee,
                "name": "Managed User",
                "role": "USER",
                "password": user_password.get_secret_value(),
                "password_confirm": user_password.get_secret_value(),
            },
        )
        assert created_user.status_code == 201
        user = created_user.json()
        updated = await admin_http.patch(
            f"{USERS}/{user['user_id']}",
            json={"name": "Managed User Updated", "role": "ADMIN"},
        )
        assert updated.status_code == 403
        updated = await admin_http.patch(
            f"{USERS}/{user['user_id']}", json={"name": "Managed User Updated"},
        )
        assert updated.status_code == 200 and updated.json()["role"] == "USER"
        assert updated.json()["name"] == "Managed User Updated"
        assert (await admin_http.patch(
            f"{USERS}/{user['user_id']}", json={"employee_id": "mutated"}
        )).status_code == 400
        disabled = await admin_http.put(
            f"{USERS}/{user['user_id']}/status", json={"status": "DISABLED"}
        )
        assert disabled.status_code == 200 and disabled.json()["status"] == "DISABLED"
        new_password = password()
        assert (await admin_http.post(
            f"{USERS}/{user['user_id']}/reset-password",
            json={
                "new_password": new_password.get_secret_value(),
                "new_password_confirm": new_password.get_secret_value(),
            },
        )).status_code == 204
        page = await admin_http.get(
            USERS,
            params={"employee_id": user_employee, "role": "USER", "status": "DISABLED"},
        )
        assert page.status_code == 200
        assert page.json()["total"] == 1
        assert page.json()["items"][0]["employee_id"] == user_employee
        assert page.json()["items"][0]["last_login_at"] is None
        all_users = await admin_http.get(USERS, params={"limit": 100})
        assert all(row["role"] != "SUPER_ADMIN" for row in all_users.json()["items"])
        assert (await admin_http.get(f"{USERS}/{super_id}")).status_code == 404
        assert (await admin_http.patch(
            f"{USERS}/{super_id}", json={"name": "blocked"}
        )).status_code == 404
        assert (await admin_http.put(
            f"{USERS}/{super_id}/status", json={"status": "DISABLED"}
        )).status_code == 404
        assert (await admin_http.post(
            f"{USERS}/{super_id}/reset-password",
            json={
                "new_password": new_password.get_secret_value(),
                "new_password_confirm": new_password.get_secret_value(),
            },
        )).status_code == 404
        assert (await admin_http.delete(f"{USERS}/{super_id}")).status_code == 404
        assert (await admin_http.patch(
            f"{USERS}/{admin['user_id']}", json={"role": "USER"}
        )).status_code == 403
        assert (await admin_http.put(
            f"{USERS}/{admin['user_id']}/status", json={"status": "DISABLED"}
        )).status_code == 403
        assert (await admin_http.delete(f"{USERS}/{admin['user_id']}")).status_code == 403

    ordinary, ordinary_password = await create_account(factory, super_id, "ordinary")
    async with signed_in(factory, ordinary.employee_id, ordinary_password) as user_http:
        assert (await user_http.get(USERS)).status_code == 403
        denied_password = password()
        assert (await user_http.post(
            USERS,
            json={
                "employee_id": employee_id("denied"),
                "name": "Denied",
                "role": "USER",
                "password": denied_password.get_secret_value(),
                "password_confirm": denied_password.get_secret_value(),
            },
        )).status_code == 403


@integration
async def test_account_constraints_deleted_id_and_concurrency(factory):
    super_id, _, _ = await ensure_super_admin(factory)
    super_context = await context_for(factory, super_id)
    target_employee = employee_id("concurrent")
    target_password = password()
    payload = CreateUser(
        employee_id=target_employee,
        name="Concurrent User",
        role="USER",
        password=target_password,
        password_confirm=target_password,
    )

    async def create():
        async with factory() as db:
            return await user_admin.create_user(db, super_context, payload)

    outcomes = await asyncio.gather(create(), create(), create(), return_exceptions=True)
    successes = [item for item in outcomes if not isinstance(item, Exception)]
    conflicts = [item for item in outcomes if isinstance(item, UserAdminError)]
    assert len(successes) == 1 and len(conflicts) == 2
    assert all(error.code == "USER_ALREADY_EXISTS" for error in conflicts)
    created = successes[0]

    async with factory() as db:
        with pytest.raises(DBAPIError) as error:
            async with db.begin():
                await db.execute(
                    text("UPDATE principals SET subject='mutated' WHERE principal_id=:id"),
                    {"id": created.user_id},
                )
        assert error.value.orig.sqlstate == "42501"

    async with factory() as db:
        await user_admin.delete_user(db, super_context, created.user_id)
    with pytest.raises(UserAdminError) as error:
        async with factory() as db:
            await user_admin.create_user(db, super_context, payload)
    assert error.value.code == "USER_ALREADY_EXISTS"
    with pytest.raises(UserAdminError) as error:
        async with factory() as db:
            await user_admin.update_status(
                db, super_context, created.user_id, UpdateStatus(status="ACTIVE")
            )
    assert error.value.code == "INVALID_USER_STATE"
    async with factory() as db:
        assert await db.scalar(text(
            "SELECT count(*) FROM principals WHERE issuer='local' AND subject=:subject"
        ), {"subject": target_employee}) == 1
        assert await db.scalar(text(
            "SELECT status FROM user_accounts WHERE user_id=:id"
        ), {"id": created.user_id}) == "DELETED"

@integration
async def test_private_document_deny_overrides_membership_except_super_admin(factory, store):
    from tests.test_phase2_knowledge_permissions import create_kb, kb_signed_in, seed_document
    from tests.test_v5_knowledge import member

    sa, login, password = await ensure_super_admin(factory)
    admin, _ = await create_account(factory, sa, "deny-admin", role="ADMIN")
    user, _ = await create_account(factory, sa, "deny-user")
    async with kb_signed_in(factory, store, login, password) as http:
        kb = await create_kb(http, f"deny-{uuid4().hex}", "private", False)
        path = f"/api/v1/knowledge/{kb['kb_id']}"
        await member(http, path, admin.user_id)
        await member(http, path, user.user_id, 1)
    doc, _ = await seed_document(factory, sa, UUID(kb["kb_id"]))
    async with factory.begin() as db:
        target = await db.scalar(text(
            "SELECT processing_doc_id FROM v5_documents WHERE document_id=:doc"
        ), {"doc": doc})

        async def visible(principal, action):
            return await db.scalar(select(Doc.kb_document_id).where(
                Doc.kb_document_id == target, ResourcePredicates(principal).document(action)
            )) is not None

        async def deny(principal, action):
            await db.execute(text("""
                INSERT INTO resource_grants(grant_id, grantee_id, doc_id, action, effect)
                VALUES(:id, :principal, :doc, :action, 'deny')
            """), {"id": uuid4(), "principal": principal, "doc": target, "action": action})

        for principal in (user.user_id, admin.user_id, sa):
            for action in ("view", "search", "download"):
                assert await visible(principal, action)
            for action in ("download", "search", "reuse", "process"):
                permitted = action in ("download", "search") or principal != user.user_id
                assert await visible(principal, action) == permitted
                grant_id = uuid4()
                await db.execute(text("""
                    INSERT INTO resource_grants(grant_id, grantee_id, kb_id, action, effect)
                    VALUES(:id, :principal, :kb, :action, 'deny')
                """), {"id": grant_id, "principal": principal, "kb": UUID(kb["kb_id"]), "action": action})
                assert await visible(principal, action) == (principal == sa)
                assert await visible(principal, "view")
                await db.execute(text("""
                    UPDATE resource_grants SET revoked_at=clock_timestamp(),rev=rev+1 WHERE grant_id=:id
                """), {"id": grant_id})
                assert await visible(principal, action) == permitted
            await deny(principal, "search")
            assert await visible(principal, "search") == (principal == sa)
            assert await visible(principal, "view")
            assert await visible(principal, "download")
            await deny(principal, "view")
            for action in ("view", "search", "download", "history", "preview"):
                assert await visible(principal, action) == (principal == sa)


@integration
async def test_super_admin_resource_access_deleted_owner_and_history(factory, store):
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    owner, _ = await create_account(factory, super_id, "owner")
    admin, _ = await create_account(factory, super_id, "resource-admin", role="ADMIN")
    super_context = await context_for(factory, super_id)
    kb_id, doc_id, content_id, object_id = uuid4(), uuid4(), uuid4(), uuid4()
    async with factory.begin() as db:
        generation = await db.scalar(text("SELECT nextval('storage_generation')"))
        await db.execute(text("""
            INSERT INTO stored_objects(object_id,generation,backend,object_key,object_version,
                                       checksum,size,state)
            VALUES(:object_id,:generation,'local',:object_key,'v1',
                   decode(repeat('11',32),'hex'),1,'live')
        """), {"object_id": object_id, "generation": generation, "object_key": "user-admin/" + object_id.hex})
        await db.execute(text("""
            INSERT INTO contents(content_id,domain,sha256,size,object_id,generation,state)
            VALUES(:content_id,'user-admin',:sha256,1,:object_id,:generation,'verified')
        """), {
            "content_id": content_id, "object_id": object_id, "generation": generation,
            "sha256": secrets.token_bytes(32),
        })
        await db.execute(text("""
            INSERT INTO v5_knowledge_bases(
                kb_id,owner_id,slug,state,settings,confidential
            ) VALUES(:kb_id,:owner_id,:slug,'active','{}'::jsonb,false)
        """), {"kb_id": kb_id, "owner_id": owner.user_id, "slug": "deleted-owner-" + kb_id.hex[:12]})
        await db.execute(text("""
            INSERT INTO kb_documents(kb_document_id,kb_id,content_id,creator_id,name,state,metadata)
            VALUES(:doc_id,:kb_id,:content_id,:creator_id,'Historical document','active','{}'::jsonb)
        """), {
            "doc_id": doc_id, "kb_id": kb_id, "content_id": content_id,
            "creator_id": owner.user_id,
        })

    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(KB).where(
            KB.kb_id == kb_id, ResourcePredicates(admin.user_id).library("view")
        )) == 0
        assert await db.scalar(select(func.count()).select_from(KB).where(
            KB.kb_id == kb_id, ResourcePredicates(super_id).library("view")
        )) == 1
        assert await db.scalar(select(Doc.kb_document_id).where(
            Doc.kb_document_id == doc_id, ResourcePredicates(admin.user_id).document("view")
        )) is None
        assert await db.scalar(select(Doc.kb_document_id).where(
            Doc.kb_document_id == doc_id, ResourcePredicates(super_id).document("view")
        )) == doc_id

    async with factory.begin() as db:
        for target in ({"kb_id": kb_id}, {"doc_id": doc_id}):
            await db.execute(text("""
                INSERT INTO resource_grants(grant_id,grantee_id,kb_id,doc_id,action,effect)
                VALUES(:grant_id,:grantee_id,:kb_id,:doc_id,'view','allow')
            """), {
                "grant_id": uuid4(), "grantee_id": admin.user_id,
                "kb_id": target.get("kb_id"), "doc_id": target.get("doc_id"),
            })
    async with factory.begin() as db:
        # The historical document defaults to confidential. Membership alone cannot expose it.
        assert await db.scalar(select(Doc.kb_document_id).where(
            Doc.kb_document_id == doc_id, ResourcePredicates(admin.user_id).document("view")
        )) is None
        await db.execute(text("UPDATE user_accounts SET can_view_confidential=true WHERE user_id=:id"),
                         {"id": admin.user_id})
    async with factory() as db:
        assert await db.scalar(select(Doc.kb_document_id).where(
            Doc.kb_document_id == doc_id, ResourcePredicates(admin.user_id).document("view")
        )) == doc_id

    async with factory() as db:
        await user_admin.delete_user(db, super_context, owner.user_id)
    async with factory() as db:
        preserved = (await db.execute(text("""
            SELECT k.owner_id,d.creator_id,k.state,d.state
            FROM v5_knowledge_bases k JOIN kb_documents d USING(kb_id)
            WHERE k.kb_id=:kb_id AND d.kb_document_id=:doc_id
        """), {"kb_id": kb_id, "doc_id": doc_id})).one()
        assert tuple(preserved) == (owner.user_id, owner.user_id, "active", "active")
        assert await resolve_account_display(db, owner.user_id) == DELETED_ACCOUNT_LABEL

    async with signed_in(factory, super_employee, super_password) as http:
        app = http._transport.app
        app.include_router(knowledge_api.router, prefix="/api/v1")
        app.dependency_overrides[private_assets_api.storage] = lambda: store
        libraries = await http.get("/api/v1/knowledge")
        assert libraries.status_code == 200, libraries.text
        found = [item for item in libraries.json() if item["kb_id"] == str(kb_id)]
        assert len(found) == 1 and found[0]["owner_display"] == DELETED_ACCOUNT_LABEL
        document = await http.get(f"/api/v1/knowledge/{kb_id}/documents/{doc_id}")
        assert document.status_code == 200, document.text
        assert document.json()["creator_display"] == DELETED_ACCOUNT_LABEL

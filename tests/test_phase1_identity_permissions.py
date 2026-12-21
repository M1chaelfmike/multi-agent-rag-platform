"""Phase 1 identity, confidentiality and configuration ACL integration checks."""
from __future__ import annotations

import asyncio
from functools import wraps
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import Depends
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api import (
    dynamic_configuration,
    infrastructure,
    model_calls,
    model_dispatch,
    model_management,
    node_model_profiles,
    providers,
    studio_lifecycle,
    system_settings,
)
from app.api.model_management import require_model_admin
from app.db import bootstrap_runtime as runtime, bootstrap_v5 as v5
from app.db.bootstrap_store import Candidate
from app.models.knowledge import Grant
from app.schemas.user_admin import CreateUser, UpdateStatus, UpdateUser
from app.services import user_admin
from app.services.user_admin import UserAdminError
from app.services.user_display import DELETED_ACCOUNT_LABEL, resolve_account_display
from tests.test_v5_identity import HEADERS, client
from tests.test_v5_user_admin import (
    context_for,
    create_account,
    ensure_super_admin,
    password,
    signed_in,
)

USERS = "/api/v1/users"
SESSION = "/api/v1/auth/session"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE", "")
        if not database.startswith("cdp_v5_confidential_"):
            pytest.skip("Requires dedicated confidential integration database")

        async def execute():
            credentials = json.loads(
                Path(os.environ["CDP_USER_ADMIN_TEST_CREDENTIALS"]).read_text(encoding="utf8")
            )
            candidate = Candidate(
                host="127.0.0.1",
                port=int(os.getenv("CDP_USER_ADMIN_TEST_PORT", "5432")),
                database=database,
                username=v5.V5_APP,
                password=credentials["app"],
                ssl_mode="disable",
            )
            engine = runtime._temporary(candidate)
            try:
                async with engine.connect() as connection:
                    assert await connection.scalar(text("SELECT current_database()")) == database
                    assert await connection.scalar(text("SELECT current_user")) == v5.V5_APP
                    assert await connection.scalar(
                        text("SELECT version_num FROM alembic_version")
                    ) == runtime.postgres.schema_contract()[0]
                factory = async_sessionmaker(
                    engine, expire_on_commit=False, autoflush=False
                )
                await test(factory, *args, **kwargs)
            finally:
                await engine.dispose()

        asyncio.run(asyncio.wait_for(execute(), 28))

    signature = inspect.signature(test)
    run.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[1:]
    )
    return run


async def failure(call):
    with pytest.raises(UserAdminError) as raised:
        await call()
    return raised.value


async def insert_library(factory, owner_id, *, visibility="private", label="phase1"):
    kb_id = uuid4()
    async with factory.begin() as db:
        await db.execute(text("""
            INSERT INTO v5_knowledge_bases(kb_id,owner_id,slug,visibility,state,settings,confidential)
            VALUES(:kb_id,:owner_id,:slug,:visibility,'active','{}'::jsonb,false)
        """), {
            "kb_id": kb_id,
            "owner_id": owner_id,
            "slug": f"{label}-{kb_id.hex[:12]}",
            "visibility": visibility,
        })
    return kb_id


async def insert_member(factory, kb_id, user_id):
    grant_id = uuid4()
    async with factory.begin() as db:
        await db.execute(text("""
            INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
            VALUES(:grant_id,:grantee_id,:kb_id,'view','allow')
        """), {"grant_id": grant_id, "grantee_id": user_id, "kb_id": kb_id})
    return grant_id


async def grant_state(factory, grant_id):
    async with factory() as db:
        return (await db.execute(
            select(Grant.revoked_at, Grant.rev, Grant.expiry).where(Grant.grant_id == grant_id)
        )).one()


@integration
async def test_role_matrix_crud_and_super_admin_protection(factory):
    super_id, _, _ = await ensure_super_admin(factory)
    admin, admin_password = await create_account(factory, super_id, "p1-admin", role="ADMIN")
    other_admin, _ = await create_account(factory, super_id, "p1-other-admin", role="ADMIN")
    victim, victim_password = await create_account(factory, super_id, "p1-victim")
    super_context = await context_for(factory, super_id)

    async with signed_in(factory, victim.employee_id, victim_password) as victim_http:
        async with signed_in(factory, admin.employee_id, admin_password) as admin_http:
            secret = password().get_secret_value()
            forbidden = await admin_http.post(USERS, json={
                "employee_id": "p57-" + uuid4().hex[:12],
                "name": "Forbidden SA", "role": "SUPER_ADMIN",
                "password": secret, "password_confirm": secret,
            })
            assert forbidden.status_code == 400
            assert (await admin_http.patch(f"{USERS}/{admin.user_id}", json={"role": "SUPER_ADMIN"})).status_code == 400
            # SA accounts are concealed from administrators by the user API.
            assert (await admin_http.patch(f"{USERS}/{super_id}", json={"name": "Denied"})).status_code == 404
            denied = await admin_http.post(USERS, json={
                "employee_id": "phase1-" + uuid4().hex[:12],
                "name": "Forbidden Admin",
                "role": "ADMIN",
                "password": "Strong!Password123",
                "password_confirm": "Strong!Password123",
            })
            assert denied.status_code == 403
            allowed = await admin_http.post(USERS, json={
                "employee_id": "phase1-" + uuid4().hex[:12],
                "name": "Allowed User",
                "role": "USER",
                "password": "Strong!Password123",
                "password_confirm": "Strong!Password123",
            })
            assert allowed.status_code == 201
            visible_users = await admin_http.get(USERS)
            assert visible_users.status_code == 200
            assert all(row["role"] == "USER" for row in visible_users.json()["items"])
            assert (await admin_http.delete(f"{USERS}/{victim.user_id}")).status_code == 204
            assert (await admin_http.delete(f"{USERS}/{admin.user_id}")).status_code == 403
            assert (await admin_http.delete(f"{USERS}/{other_admin.user_id}")).status_code == 403
            role_change = await admin_http.patch(
                f"{USERS}/{allowed.json()['user_id']}", json={"role": "ADMIN"}
            )
            assert role_change.status_code == 403
        assert (await victim_http.get(SESSION)).status_code == 401

    secret = password()
    reused = CreateUser(
        employee_id=victim.employee_id,
        name="Reused Identity",
        role="USER",
        password=secret,
        password_confirm=secret,
    )
    async with factory() as db:
        error = await failure(lambda: user_admin.create_user(db, super_context, reused))
    assert error.code == "USER_ALREADY_EXISTS"

    target_admin, _ = await create_account(factory, super_id, "p1-admin-target", role="ADMIN")
    async with factory() as db:
        changed = await user_admin.update_user(
            db, super_context, target_admin.user_id, UpdateUser(role="USER")
        )
    assert changed.role == "USER"
    async with factory() as db:
        await user_admin.delete_user(db, super_context, target_admin.user_id)

    for operation in (
        lambda db: user_admin.delete_user(db, super_context, super_id),
        lambda db: user_admin.update_status(
            db, super_context, super_id, UpdateStatus(status="DISABLED")
        ),
        lambda db: user_admin.update_user(
            db, super_context, super_id, UpdateUser(role="USER")
        ),
    ):
        async with factory() as db:
            error = await failure(lambda operation=operation: operation(db))
        assert error.status in {403, 404}


@integration
async def test_confidential_grant_matrix_and_audit(factory):
    super_id, _, _ = await ensure_super_admin(factory)
    unqualified, _ = await create_account(factory, super_id, "p1-cu-admin", role="ADMIN")
    qualified, _ = await create_account(factory, super_id, "p1-cq-admin", role="ADMIN")
    target_admin, _ = await create_account(factory, super_id, "p1-ct-admin", role="ADMIN")
    target_user, _ = await create_account(factory, super_id, "p1-ct-user")
    ordinary, _ = await create_account(factory, super_id, "p1-c-user")
    super_context = await context_for(factory, super_id)
    unqualified_context = await context_for(factory, unqualified.user_id)
    qualified_context = await context_for(factory, qualified.user_id)
    ordinary_context = await context_for(factory, ordinary.user_id)

    async with factory() as db:
        await user_admin.set_confidential_permission(
            db, super_context, qualified.user_id, granted=True, expected=False
        )
        await user_admin.set_confidential_permission(
            db, super_context, target_admin.user_id, granted=True, expected=False
        )
        revoked = await user_admin.set_confidential_permission(
            db, super_context, target_admin.user_id, granted=False, expected=True
        )
    assert revoked.can_view_confidential is False

    async with factory() as db:
        error = await failure(lambda: user_admin.set_confidential_permission(
            db, unqualified_context, target_user.user_id, granted=True, expected=False
        ))
    assert error.code == "CONFIDENTIAL_PERMISSION_REQUIRED"
    async with factory() as db:
        error = await failure(lambda: user_admin.set_confidential_permission(
            db, qualified_context, target_admin.user_id, granted=True, expected=False
        ))
    assert error.code == "FORBIDDEN"
    async with factory() as db:
        error = await failure(lambda: user_admin.set_confidential_permission(
            db, ordinary_context, target_user.user_id, granted=True, expected=False
        ))
    assert error.code == "FORBIDDEN"
    async with factory() as db:
        error = await failure(lambda: user_admin.set_confidential_permission(
            db, super_context, super_id, granted=False, expected=True
        ))
    assert error.code == "SUPER_ADMIN_PERMISSION_IMMUTABLE"

    async with factory() as db:
        granted = await user_admin.set_confidential_permission(
            db, qualified_context, target_user.user_id, granted=True, expected=False
        )
        assert granted.can_view_confidential is True
        revoked = await user_admin.set_confidential_permission(
            db, qualified_context, target_user.user_id, granted=False, expected=True
        )
        assert revoked.can_view_confidential is False
    audit_engine = create_async_engine(os.environ["CDP_PHASE1_AUDIT_DATABASE_URL"])
    try:
        async with audit_engine.connect() as connection:
            events = (await connection.execute(text("""
            SELECT action,outcome,details FROM identity_audit_events
            WHERE target_user_id=:target AND action LIKE 'user.confidential_view.%'
            ORDER BY occurred_at
            """), {"target": target_user.user_id})).all()
    finally:
        await audit_engine.dispose()
    allowed_events = [row for row in events if row[1] != "deny"]
    denied_events = [row for row in events if row[1] == "deny"]
    assert [row[0] for row in allowed_events] == [
        "user.confidential_view.granted",
        "user.confidential_view.revoked",
    ]
    assert len(denied_events) == 2
    assert all(row[2]["result"] == "denied" for row in denied_events)
    assert allowed_events[0][2]["result"] == "success"
    assert allowed_events[0][2]["before"] is False and allowed_events[0][2]["after"] is True
    assert "password" not in str(events).lower() and "token" not in str(events).lower()


@integration
async def test_delete_and_disable_lifecycle(factory):
    super_id, _, _ = await ensure_super_admin(factory)
    super_context = await context_for(factory, super_id)
    target_admin, admin_password = await create_account(
        factory, super_id, "p1-del-admin", role="ADMIN"
    )
    retained_user, _ = await create_account(factory, super_id, "p1-retained")
    private_kb = await insert_library(factory, super_id)
    public_kb = await insert_library(factory, super_id, visibility="public")
    admin_private = await insert_member(factory, private_kb, target_admin.user_id)
    retained_membership = await insert_member(factory, private_kb, retained_user.user_id)
    admin_public = await insert_member(factory, public_kb, target_admin.user_id)
    async with factory() as db:
        await user_admin.set_confidential_permission(
            db, super_context, target_admin.user_id, granted=True, expected=False
        )

    async with signed_in(factory, target_admin.employee_id, admin_password) as http:
        async with factory() as db:
            await user_admin.delete_user(db, super_context, target_admin.user_id)
        assert (await http.get(SESSION)).status_code == 401

    assert (await grant_state(factory, admin_private))[0] is not None
    assert (await grant_state(factory, retained_membership))[0] is None
    assert (await grant_state(factory, admin_public))[0] is None
    async with factory() as db:
        kb_count = await db.scalar(text("""
            SELECT count(*) FROM v5_knowledge_bases WHERE kb_id IN (:a,:b)
        """), {"a": private_kb, "b": public_kb})
        assert kb_count == 2
        account = (await db.execute(text("""
            SELECT status,can_view_confidential FROM user_accounts WHERE user_id=:id
        """), {"id": target_admin.user_id})).one()
        assert tuple(account) == ("DELETED", False)
        assert await resolve_account_display(db, target_admin.user_id) == DELETED_ACCOUNT_LABEL

    deleted_user, deleted_password = await create_account(factory, super_id, "p1-del-user")
    deleted_membership = await insert_member(factory, private_kb, deleted_user.user_id)
    async with signed_in(factory, deleted_user.employee_id, deleted_password) as http:
        async with factory() as db:
            await user_admin.delete_user(db, super_context, deleted_user.user_id)
        assert (await http.get(SESSION)).status_code == 401
    assert (await grant_state(factory, deleted_membership))[0] is not None
    assert (await grant_state(factory, retained_membership))[0] is None
    async with factory() as db:
        assert await db.scalar(text("""
            SELECT count(*) FROM v5_knowledge_bases WHERE kb_id=:kb
        """), {"kb": private_kb}) == 1

    disabled, _ = await create_account(factory, super_id, "p1-disabled")
    disabled_kb = await insert_library(factory, super_id)
    disabled_grant = await insert_member(factory, disabled_kb, disabled.user_id)
    async with factory() as db:
        await user_admin.set_confidential_permission(
            db, super_context, disabled.user_id, granted=True, expected=False
        )
        await user_admin.update_status(
            db, super_context, disabled.user_id, UpdateStatus(status="DISABLED")
        )
    assert (await grant_state(factory, disabled_grant))[0] is None
    async with factory() as db:
        disabled_account = (await db.execute(text("""
            SELECT status,can_view_confidential FROM user_accounts WHERE user_id=:id
        """), {"id": disabled.user_id})).one()
        assert tuple(disabled_account) == ("DISABLED", True)
    async with factory() as db:
        await user_admin.set_confidential_permission(
            db, super_context, disabled.user_id, granted=False, expected=True
        )
        await user_admin.update_status(
            db, super_context, disabled.user_id, UpdateStatus(status="ACTIVE")
        )
        enabled_account = (await db.execute(text("""
            SELECT status,can_view_confidential FROM user_accounts WHERE user_id=:id
        """), {"id": disabled.user_id})).one()
        assert tuple(enabled_account) == ("ACTIVE", False)
    assert (await grant_state(factory, disabled_grant))[0] is None


@integration
async def test_configuration_acl_rejects_admin_and_token(factory):
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    admin, admin_password = await create_account(factory, super_id, "p1-cfg-admin", role="ADMIN")
    user, user_password = await create_account(factory, super_id, "p57-user")

    mutation_routes = [
        ("POST", "/api/v1/settings/dynamic-config/check-readiness"),
        ("POST", "/api/v1/agent/model-profiles/validate"),
        ("POST", "/api/v1/models"),
        ("POST", "/api/v1/models/probe"),
        ("PUT", "/api/v1/models/defaults/chat"),
        ("PUT", "/api/v1/models/defaults/vlm-caption"),
        ("PUT", "/api/v1/models/defaults/knowledge-base"),
        ("POST", "/api/v1/models/registry"),
        ("PATCH", f"/api/v1/models/registry/{uuid4()}"),
        ("PUT", f"/api/v1/models/registry/{uuid4()}/lifecycle"),
        ("DELETE", f"/api/v1/models/registry/{uuid4()}"),
        ("POST", f"/api/v1/models/registry/{uuid4()}/vision/remove"),
        ("POST", f"/api/v1/models/registry/{uuid4()}/verify"),
        ("PATCH", f"/api/v1/models/{uuid4()}"),
        ("PUT", f"/api/v1/models/{uuid4()}/default"),
        ("POST", f"/api/v1/models/{uuid4()}/verify"),
        ("POST", "/api/v1/settings/provider-runtime/local/test"),
        ("POST", "/api/v1/settings/provider-runtime/local/test-current"),
        ("POST", "/api/v1/settings/provider-runtime/local/impact"),
        ("PUT", "/api/v1/settings/provider-runtime/local"),
        ("POST", "/api/v1/settings/provider-runtime/local/restore"),
        ("POST", "/api/v1/settings/infrastructure-runtime/minio/test"),
        ("POST", "/api/v1/settings/infrastructure-runtime/minio/test-current"),
        ("POST", "/api/v1/settings/infrastructure-runtime/minio/initialize-resources"),
        ("PUT", "/api/v1/settings/infrastructure-runtime/minio"),
        ("POST", "/api/v1/settings/infrastructure-runtime/minio/restore"),
        ("PUT", "/api/v1/settings/dynamic-config/provider.local"),
        ("POST", "/api/v1/settings/dynamic-config/provider.local/restore"),
        ("POST", "/api/v1/settings/connections/minio"),
        ("POST", "/api/v1/settings/connections/minio/draft"),
        ("POST", "/api/v1/settings/connections/database"),
        ("POST", "/api/v1/settings/processing/preview"),
        ("POST", "/api/v1/settings/worker/preview"),
        ("POST", "/api/v1/settings/chunking/preview"),
        ("POST", "/api/v1/settings/retrieval/preview"),
        ("POST", "/api/v1/settings/providers/preview"),
        ("POST", "/api/v1/agent/model-profiles"),
        ("PUT", f"/api/v1/agent/model-profiles/{uuid4()}"),
    ]
    management_read_routes = [
        "/api/v1/models",
        "/api/v1/models?include_hidden=true",
        "/api/v1/settings/database-status",
        "/api/v1/settings/history/worker/main/version",
        "/api/v1/settings/infrastructure-runtime/milvus",
        "/api/v1/settings/infrastructure-runtime/mineru",
        "/api/v1/settings/processing",
        "/api/v1/settings/chunking",
        "/api/v1/settings/retrieval",
        "/api/v1/settings/worker",
        "/api/v1/studio/operations",
        "/api/v1/studio/indexed-count",
        "/api/v1/studio/model-observations",
        "/api/v1/studio/storage-audit",
        "/api/v1/providers",
        "/api/v1/model-calls",
        "/api/v1/models/registry/catalog/local",
        "/api/v1/models/defaults",
        f"/api/v1/models/{uuid4()}",
        "/api/v1/models/defaults/events",
        "/api/v1/models/registry/defaults",
        "/api/v1/models/registry-preview",
        "/api/v1/models/registry",
        f"/api/v1/models/registry/{uuid4()}/disable-impact",
        f"/api/v1/models/registry/{uuid4()}/delete-impact",
        f"/api/v1/models/registry/{uuid4()}/vision/disable-impact",
        f"/api/v1/models/{uuid4()}/disable-impact",
        f"/api/v1/models/{uuid4()}/events",
        "/api/v1/settings/diagnostics",
        "/api/v1/settings/worker-status",
        "/api/v1/settings/audit",
        "/api/v1/settings/history/worker/main",
        "/api/v1/settings/infrastructure",
        "/api/v1/settings/dynamic-config/status",
        "/api/v1/settings/dynamic-config/provider.local",
        "/api/v1/settings/dynamic-config/provider.local/history",
        "/api/v1/settings/provider-runtime",
        "/api/v1/settings/infrastructure-runtime/minio",
        "/api/v1/agent/workflows",
        "/api/v1/agent/model-profiles",
        "/api/v1/studio/model-invocations",
    ]

    async def check_denied(http, status):
        app = http._transport.app
        http.headers.update(HEADERS)
        for router in (
            studio_lifecycle.router,
            model_calls.router,
            model_dispatch.router,
            dynamic_configuration.router,
            providers.router,
            infrastructure.router,
            system_settings.router,
            node_model_profiles.router,
        ):
            app.include_router(router, prefix="/api/v1")
        async def acl_probe(actor: str = Depends(require_model_admin)):
            return {"actor": actor}

        app.add_api_route("/api/v1/__phase1_acl_probe", acl_probe, methods=["PUT"])
        assert (await http.put("/api/v1/__phase1_acl_probe", json={})).status_code == status
        for method, path in mutation_routes:
            response = await http.request(method, path, json={})
            assert response.status_code == status, (method, path, response.status_code, response.text)
        for path in management_read_routes:
            response = await http.get(path)
            assert response.status_code == status, (path, response.status_code, response.text)
            assert response.headers["cache-control"] == "no-store"
        choices = await http.get("/api/v1/models/choices")
        assert choices.status_code == (401 if status == 401 else 200)

    async with signed_in(factory, user.employee_id, user_password) as http:
        await check_denied(http, 403)
    async with signed_in(factory, admin.employee_id, admin_password) as http:
        await check_denied(http, 403)
        token_bypass = await http.post(
            "/api/v1/models/admin/session", json={"token": "configured-token"}
        )
        assert token_bypass.status_code == 403

    async with client(factory) as http:
        await check_denied(http, 401)
        response = await http.put(
            "/api/v1/settings/dynamic-config/provider.local",
            json={},
            headers={
                **HEADERS,
                "Authorization": "Bearer configured-model-admin-token-value",
            },
        )
        assert response.status_code == 401

    async with signed_in(factory, super_employee, super_password) as http:
        app = http._transport.app
        app.include_router(studio_lifecycle.router, prefix="/api/v1")
        app.include_router(model_calls.router, prefix="/api/v1")
        app.include_router(system_settings.router, prefix="/api/v1")
        app.state.database_runtime = SimpleNamespace(status=AsyncMock(return_value={
            "source": "bootstrap", "revision": "test-revision", "server_version": 170011,
        }))
        assert (await http.get("/api/v1/model-calls")).status_code == 200
        database = await http.get("/api/v1/settings/database-status")
        assert database.status_code == 200
        assert database.json()["server_version"] == 170011
        assert database.json()["revision"] == "test-revision"
        assert database.headers["cache-control"] == "no-store"
        assert (await http.get("/api/v1/settings/audit")).status_code == 200
        with patch.object(model_management, "get_database_manager",
                          return_value=SimpleNamespace(engine=factory.kw["bind"], session_factory=factory)):
            session = await http.get("/api/v1/models/admin/session")
            assert session.status_code == 200
            assert session.json()["authenticated"] is True
            for path in ("models", "models/registry", "studio/model-observations", "studio/operations"):
                response = await http.get("/api/v1/" + path)
                assert response.status_code == 200, path
                assert response.headers["cache-control"] == "no-store"

        async def acl_probe(actor: str = Depends(require_model_admin)):
            return {"actor": actor}

        app.add_api_route("/api/v1/__phase1_acl_probe", acl_probe, methods=["PUT"])
        assert (await http.put("/api/v1/__phase1_acl_probe", json={})).status_code == 200

"""Confidential content permission contracts on a fresh isolated PostgreSQL 17 database."""
import asyncio
from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
from uuid import uuid4

from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api import authentication as authentication_api
from app.api import chunk_builds as chunk_builds_api
from app.api import knowledge as knowledge_api
from app.api import private_assets as private_assets_api
from app.api import users as users_api
from app.db import bootstrap_postgres as pg
from app.db import bootstrap_runtime as runtime
from app.db import bootstrap_v5 as v5
from app.db.bootstrap_store import Candidate
from app.schemas.user_admin import ConfidentialPermissionChange, UpdateUser
from tests.test_v5_assets import ROOT as ASSET_ROOT
from tests.test_v5_assets import accepted, pdf, store, upload
from tests.test_v5_identity import HEADERS, LOGIN, client
from tests.test_v5_knowledge import ROOT, attach, document, member
from tests.test_v5_user_admin import create_account, ensure_super_admin

USERS = "/api/v1/users"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_CONFIDENTIAL_TEST_DATABASE", "")
        if not database.startswith("cdp_v5_confidential_"):
            pytest.skip("Requires explicit confidential-view test database opt-in")

        async def execute():
            credentials = (
                os.getenv("CDP_CONFIDENTIAL_TEST_CREDENTIALS")
                or os.getenv("CDP_S72_TEST_CREDENTIALS")
            )
            if not credentials:
                raise RuntimeError("Confidential-view test credentials are required")
            password = SecretStr(json.loads(
                Path(credentials).read_text(encoding="utf8")
            )["app"])
            port = int(os.getenv("CDP_CONFIDENTIAL_TEST_PORT", "5432"))
            os.environ.setdefault(
                "CDP_SETUP_DATABASE_TARGETS", f"127.0.0.1:{port}"
            )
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
                    identity = await raw.fetchrow(
                        "SELECT current_database(), current_user, session_user"
                    )
                    assert tuple(identity) == (
                        database, v5.V5_APP, v5.V5_APP,
                    )
                    await raw.execute(
                        "SET lock_timeout='3s'; SET statement_timeout='10s'"
                    )

                connection.run_async(check_target)

            try:
                async with engine.connect() as connection:
                    revision = await connection.scalar(
                        text("SELECT version_num FROM alembic_version")
                    )
                    assert revision >= v5.CONFIDENTIAL_VIEW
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
                await test(factory, *args, **kwargs)
            finally:
                await engine.dispose()

        asyncio.run(asyncio.wait_for(execute(), 60))
    signature = inspect.signature(test)
    run.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[1:]
    )
    return run


@asynccontextmanager
async def signed_in(factory, store, employee_id, password):
    async with client(factory) as http:
        app = http._transport.app
        for router in (
            users_api.router,
            knowledge_api.router,
            private_assets_api.router,
            chunk_builds_api.router,
        ):
            app.include_router(router, prefix="/api/v1")
        app.dependency_overrides[private_assets_api.storage] = lambda: store
        http.headers.update(HEADERS)
        response = await http.post(LOGIN, json={
            "employee_id": employee_id,
            "password": password.get_secret_value(),
        })
        assert response.status_code == 204, response.text
        yield http


async def confidential_audit(target_user_id):
    url = os.environ["CDP_CONFIDENTIAL_AUDIT_DATABASE_URL"]
    engine = create_async_engine(url)
    try:
        async with engine.connect() as connection:
            rows = (await connection.execute(text("""
                SELECT actor_id,target_user_id,action,outcome,details,occurred_at
                FROM identity_audit_events
                WHERE target_user_id=:target
                  AND action LIKE 'user.confidential_view.%'
                ORDER BY occurred_at,event_id
            """), {"target": target_user_id})).all()
            events = []
            for actor_id, target_id, action, outcome, details, occurred_at in rows:
                value = json.loads(details) if isinstance(details, str) else details
                events.append({
                    "actor_id": actor_id,
                    "target_user_id": target_id,
                    "action": action,
                    "outcome": outcome,
                    "details": value,
                    "occurred_at": occurred_at,
                })
            return events
    finally:
        await engine.dispose()


def test_update_user_confidential_permission_schema():
    UpdateUser(name="Name")
    payload = ConfidentialPermissionChange(expected_can_view_confidential=False)
    assert payload.expected_can_view_confidential is False
    with pytest.raises(ValidationError):
        UpdateUser(name="Name", can_view_confidential=True, expected_can_view_confidential=False)
    with pytest.raises(ValidationError):
        ConfidentialPermissionChange(expected_can_view_confidential="false")
    with pytest.raises(ValidationError):
        ConfidentialPermissionChange()
    with pytest.raises(ValidationError):
        UpdateUser(can_view_confidential=True)
    with pytest.raises(ValidationError):
        UpdateUser(expected_can_view_confidential=False)
    with pytest.raises(ValidationError):
        UpdateUser()


def test_confidential_view_migration_is_registered():
    head, fingerprints = pg.schema_contract()
    assert head >= v5.CONFIDENTIAL_VIEW
    assert v5.CONFIDENTIAL_VIEW in fingerprints


@integration
async def test_confidential_permission_enforced_with_acl_and_audited(factory, store):
    authentication_api._window = authentication_api.LoginWindow()
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    admin, admin_password = await create_account(
        factory, super_id, "conf-admin", role="ADMIN"
    )
    user, user_password = await create_account(
        factory, super_id, "conf-user", role="USER"
    )
    peer, peer_password = await create_account(
        factory, super_id, "conf-peer", role="USER"
    )
    assert user.can_view_confidential is False
    assert admin.can_view_confidential is False

    async with (
        signed_in(factory, store, super_employee, super_password) as super_http,
        signed_in(factory, store, admin.employee_id, admin_password) as admin_http,
        signed_in(factory, store, user.employee_id, user_password) as user_http,
        signed_in(factory, store, peer.employee_id, peer_password) as peer_http,
    ):
        suffix = uuid4().hex[:8]
        confidential = (await super_http.post(ROOT, json={
            "name": "Confidential " + suffix,
            "description": "Sealed content",
            "visibility": "private",
            "confidentiality": True,
        })).json()
        public = (await super_http.post(ROOT, json={
            "name": "Ordinary " + suffix,
            "description": "Ordinary content",
            "visibility": "private",
            "confidentiality": False,
        })).json()
        confidential_path = ROOT + "/" + confidential["kb_id"]
        public_path = ROOT + "/" + public["kb_id"]

        asset = accepted(await upload(
            super_http, pdf(), key="conf-asset-" + suffix, name="sealed.pdf"
        ))
        secret_doc = document(await attach(
            super_http, confidential_path, asset,
            key="conf-doc-" + suffix, name="sealed.pdf",
        ))
        public_doc = document(await attach(
            super_http, public_path, asset,
            key="public-doc-" + suffix, name="sealed.pdf",
        ))

        await member(super_http, confidential_path, user.user_id, confidential["rev"], ["view"])
        await member(super_http, public_path, user.user_id, public["rev"], ["view"])
        # Kernel reads are inherited from KB membership; no document allow is seeded.
        asset_view = await super_http.get(ASSET_ROOT + "/" + asset)
        granted_asset = await super_http.put(
            ROOT + "/grants/asset_id/" + asset + "/" + str(user.user_id),
            json={
                "rev": asset_view.json()["rev"],
                "action": "view",
                "effect": "allow",
            },
        )
        assert granted_asset.status_code == 200, granted_asset.text

        listed = (await user_http.get(ROOT, params={"limit": 100})).json()["items"]
        assert confidential["kb_id"] not in {item["kb_id"] for item in listed}
        assert public["kb_id"] in {item["kb_id"] for item in listed}
        assert (await user_http.get(confidential_path)).status_code == 404
        assert (await user_http.get(confidential_path + "/documents", params={"limit": 20})).status_code == 404
        assert (await user_http.get(confidential_path + "/documents/" + secret_doc)).status_code == 404
        assert (await user_http.get(confidential_path + "/documents/" + secret_doc + "/versions")).status_code == 404
        assert (await user_http.get(
            ASSET_ROOT + "/" + asset, params={"kb_id": confidential["kb_id"]}
        )).status_code == 404

        # Existing Asset ACL remains independent and non-confidential behavior is unchanged.
        assert (await user_http.get(ASSET_ROOT + "/" + asset)).status_code == 200
        assert (await user_http.get(public_path)).status_code == 200
        public_docs = await user_http.get(public_path + "/documents", params={"limit": 20})
        assert public_docs.status_code == 200
        assert public_doc in {item["kb_document_id"] for item in public_docs.json()["items"]}
        assert (await user_http.get(public_path + "/documents/" + public_doc)).status_code == 200
        assert (await user_http.get(public_path + "/documents/" + public_doc + "/versions")).status_code == 200
        assert (await user_http.get(
            ASSET_ROOT + "/" + asset, params={"kb_id": public["kb_id"]}
        )).status_code == 200

        # Admin has no resource ACL, so even after self-granting the permission it cannot read the KB.
        assert (await admin_http.get(confidential_path)).status_code == 404
        self_grant = await admin_http.patch(
            USERS + "/" + str(admin.user_id),
            json={
                "can_view_confidential": True,
                "expected_can_view_confidential": False,
            },
        )
        assert self_grant.status_code == 200, self_grant.text
        assert self_grant.json()["can_view_confidential"] is True
        assert (await admin_http.get(confidential_path)).status_code == 404
        assert (await admin_http.get(confidential_path + "/documents", params={"limit": 20})).status_code == 404

        permission_grant = await admin_http.patch(
            USERS + "/" + str(user.user_id),
            json={
                "can_view_confidential": True,
                "expected_can_view_confidential": False,
            },
        )
        assert permission_grant.status_code == 200, permission_grant.text
        assert permission_grant.json()["can_view_confidential"] is True
        assert (await user_http.get(confidential_path)).status_code == 200
        assert (await user_http.get(confidential_path + "/documents", params={"limit": 20})).status_code == 200
        assert (await user_http.get(confidential_path + "/documents/" + secret_doc)).status_code == 200
        assert (await user_http.get(confidential_path + "/documents/" + secret_doc + "/versions")).status_code == 200
        assert (await user_http.get(
            ASSET_ROOT + "/" + asset, params={"kb_id": confidential["kb_id"]}
        )).status_code == 200

        revoked = await admin_http.patch(
            USERS + "/" + str(user.user_id),
            json={
                "can_view_confidential": False,
                "expected_can_view_confidential": True,
            },
        )
        assert revoked.status_code == 200, revoked.text
        assert revoked.json()["can_view_confidential"] is False
        assert (await user_http.get(confidential_path)).status_code == 404
        assert (await user_http.get(confidential_path + "/documents", params={"limit": 20})).status_code == 404
        assert (await user_http.get(
            ASSET_ROOT + "/" + asset, params={"kb_id": confidential["kb_id"]}
        )).status_code == 404
        assert (await user_http.get(public_path)).status_code == 200

        conflict = await admin_http.patch(
            USERS + "/" + str(user.user_id),
            json={
                "can_view_confidential": True,
                "expected_can_view_confidential": True,
            },
        )
        assert conflict.status_code == 409
        assert conflict.json()["detail"] == "REQUEST_CONFLICT"

        forbidden = await user_http.patch(
            USERS + "/" + str(peer.user_id),
            json={
                "can_view_confidential": True,
                "expected_can_view_confidential": False,
            },
        )
        assert forbidden.status_code == 403

        # SUPER_ADMIN bypasses the permission flag but the ordinary ACL is still required for other users.
        super_read = await super_http.get(confidential_path)
        assert super_read.status_code == 200
        assert (await super_http.get(confidential_path + "/documents/" + secret_doc)).status_code == 200
        super_grant = await super_http.patch(
            USERS + "/" + str(user.user_id),
            json={
                "can_view_confidential": True,
                "expected_can_view_confidential": False,
            },
        )
        assert super_grant.status_code == 200
        assert (await user_http.get(confidential_path)).status_code == 200
        super_revoke = await super_http.patch(
            USERS + "/" + str(user.user_id),
            json={
                "can_view_confidential": False,
                "expected_can_view_confidential": True,
            },
        )
        assert super_revoke.status_code == 200
        assert (await user_http.get(confidential_path)).status_code == 404

        events = await confidential_audit(user.user_id)
        assert len(events) == 4
        assert [(event["action"], event["outcome"]) for event in events] == [
            ("user.confidential_view.granted", "allow"),
            ("user.confidential_view.revoked", "revoke"),
            ("user.confidential_view.granted", "allow"),
            ("user.confidential_view.revoked", "revoke"),
        ]
        assert [event["details"]["from"] for event in events] == [False, True, False, True]
        assert [event["details"]["to"] for event in events] == [True, False, True, False]
        assert [event["actor_id"] for event in events] == [
            admin.user_id, admin.user_id, super_id, super_id
        ]
        assert all(event["target_user_id"] == user.user_id for event in events)
        assert all(event["occurred_at"] is not None for event in events)


@integration
async def test_owner_options_server_search_is_acl_scoped(factory, store):
    authentication_api._window = authentication_api.LoginWindow()
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    suffix = uuid4().hex[:10]
    normal, normal_password = await create_account(
        factory, super_id, "owner-search", role="USER",
        name="Owner Search Normal " + suffix,
    )
    deleted, deleted_password = await create_account(
        factory, super_id, "owner-deleted", role="USER",
        name="Owner Search Deleted " + suffix,
    )
    observer, observer_password = await create_account(
        factory, super_id, "owner-observer", role="USER",
    )
    async with (
        signed_in(factory, store, super_employee, super_password) as super_http,
        signed_in(factory, store, normal.employee_id, normal_password) as normal_http,
        signed_in(factory, store, deleted.employee_id, deleted_password) as deleted_http,
        signed_in(factory, store, observer.employee_id, observer_password) as observer_http,
    ):
        assert (await normal_http.post(ROOT, json={"name": "Normal KB " + suffix})).status_code == 201
        assert (await deleted_http.post(ROOT, json={"name": "Deleted KB " + suffix})).status_code == 201
        assert (await super_http.delete(USERS + "/" + str(deleted.user_id))).status_code == 204

        by_name = await super_http.get(
            ROOT + "/owner-options", params={"q": normal.name}
        )
        assert by_name.status_code == 200, by_name.text
        matches = [item for item in by_name.json()["items"] if item["owner_id"] == str(normal.user_id)]
        assert len(matches) == 1
        assert matches[0]["label"] == normal.name
        assert matches[0]["employee_id"] == normal.employee_id
        assert matches[0]["owner_status"] == "normal"

        by_employee = await super_http.get(
            ROOT + "/owner-options", params={"q": normal.employee_id}
        )
        assert any(item["owner_id"] == str(normal.user_id) for item in by_employee.json()["items"])

        deleted_by_name = await super_http.get(
            ROOT + "/owner-options", params={"q": deleted.name}
        )
        deleted_items = deleted_by_name.json()["items"]
        assert len(deleted_items) == 1
        assert deleted_items[0] == {
            "label": "账号已删除",
            "employee_id": None,
            "owner_id": None,
            "owner_status": "deleted",
        }
        deleted_by_employee = await super_http.get(
            ROOT + "/owner-options", params={"q": deleted.employee_id}
        )
        assert deleted_by_employee.json()["items"] == deleted_items

        hidden = await observer_http.get(
            ROOT + "/owner-options", params={"q": normal.employee_id}
        )
        assert hidden.status_code == 200
        assert hidden.json()["items"] == []


@integration
async def test_owner_options_cap_preserves_deleted_and_unknown_options(factory, store):
    authentication_api._window = authentication_api.LoginWindow()
    super_id, _, _ = await ensure_super_admin(factory)
    actor, actor_password = await create_account(
        factory, super_id, "owner-cap-actor", role="USER"
    )
    suffix = uuid4().hex[:10]
    normal_ids = [uuid4() for _ in range(101)]
    deleted_id, unknown_id = uuid4(), uuid4()
    principals = [
        {
            "user_id": user_id,
            "subject": f"{suffix}-normal-{index:03d}",
            "status": "active",
        }
        for index, user_id in enumerate(normal_ids)
    ]
    principals.extend([
        {"user_id": deleted_id, "subject": f"{suffix}-deleted", "status": "disabled"},
        {"user_id": unknown_id, "subject": f"{suffix}-unknown", "status": "active"},
    ])
    accounts = [
        {
            "user_id": user_id,
            "name": f"搜索用户 {suffix}-{index:03d}",
            "status": "ACTIVE",
        }
        for index, user_id in enumerate(normal_ids)
    ]
    accounts.append({
        "user_id": deleted_id,
        "name": f"已删除 {suffix}",
        "status": "DELETED",
    })
    owners = [(user_id, f"normal-{index:03d}") for index, user_id in enumerate(normal_ids)]
    owners.extend([(deleted_id, "deleted"), (unknown_id, "unknown")])
    libraries = [
        {
            "kb_id": uuid4(),
            "owner_id": owner_id,
            "name": f"Owner cap {label} {suffix}",
            "slug": f"owner-cap-{label}-{suffix}",
        }
        for owner_id, label in owners
    ]
    grants = [
        {
            "grant_id": uuid4(),
            "grantee_id": actor.user_id,
            "kb_id": library["kb_id"],
        }
        for library in libraries
    ]
    async with factory.begin() as db:
        await db.execute(text("""
            INSERT INTO principals(
                principal_id,issuer,subject,kind,status,auth_epoch
            ) VALUES(:user_id,'local',:subject,'user',:status,0)
        """), principals)
        await db.execute(text("""
            INSERT INTO user_accounts(user_id,name,role,status)
            VALUES(:user_id,:name,'USER',:status)
        """), accounts)
        await db.execute(text("""
            INSERT INTO v5_knowledge_bases(
                kb_id,owner_id,name,slug,state,visibility,confidential,settings
            ) VALUES(
                :kb_id,:owner_id,:name,:slug,'active','private',false,'{}'::jsonb
            )
        """), libraries)
        await db.execute(text("""
            INSERT INTO resource_grants(
                grant_id,grantee_id,kb_id,action,effect
            ) VALUES(:grant_id,:grantee_id,:kb_id,'view','allow')
        """), grants)

    async with signed_in(
        factory, store, actor.employee_id, actor_password
    ) as actor_http:
        response = await actor_http.get(
            ROOT + "/owner-options", params={"q": suffix}
        )
        assert response.status_code == 200, response.text
        items = response.json()["items"]
        assert len(items) == 102
        assert len([item for item in items if item["owner_status"] == "normal"]) == 100
        assert [item for item in items if item["owner_status"] == "deleted"] == [{
            "label": "账号已删除",
            "employee_id": None,
            "owner_id": None,
            "owner_status": "deleted",
        }]
        assert [item for item in items if item["owner_status"] == "unknown"] == [{
            "label": "未知账号",
            "employee_id": None,
            "owner_id": None,
            "owner_status": "unknown",
        }]
        assert all(
            str(deleted_id) not in item["label"]
            and str(unknown_id) not in item["label"]
            for item in items
        )


@integration
async def test_public_kb_inherits_read_access_with_confidential_qualification(factory, store):
    authentication_api._window = authentication_api.LoginWindow()
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    user, user_password = await create_account(
        factory, super_id, "public-viewer", role="USER"
    )
    assert user.can_view_confidential is False

    async with (
        signed_in(factory, store, super_employee, super_password) as super_http,
        signed_in(factory, store, user.employee_id, user_password) as user_http,
    ):
        suffix = uuid4().hex[:8]
        created = {}
        for key, visibility, confidential in (
            ("conf", "public", True),
            ("plain", "public", False),
            ("private", "private", True),
        ):
            response = await super_http.post(ROOT, json={
                "name": f"Public rule {key} {suffix}",
                "visibility": visibility,
                "confidentiality": confidential,
            })
            assert response.status_code == 201, response.text
            created[key] = response.json()

        public_conf = ROOT + "/" + created["conf"]["kb_id"]
        public_plain = ROOT + "/" + created["plain"]["kb_id"]
        private_conf = ROOT + "/" + created["private"]["kb_id"]

        assets = {
            key: accepted(await upload(
                super_http, pdf(), key=f"public-rule-{key}-{suffix}",
                name=f"{key}.pdf",
            ))
            for key in ("conf", "plain", "private")
        }
        docs = {
            "conf": document(await attach(
                super_http, public_conf, assets["conf"],
                key=f"public-conf-{suffix}", name="confidential.pdf",
                confidential=True,
            )),
            "plain": document(await attach(
                super_http, public_plain, assets["plain"],
                key=f"public-plain-{suffix}", name="plain.pdf",
                confidential=False,
            )),
            "private": document(await attach(
                super_http, private_conf, assets["private"],
                key=f"private-conf-{suffix}", name="private.pdf",
                confidential=True,
            )),
        }

        listed = await user_http.get(ROOT, params={"limit": 100})
        assert listed.status_code == 200, listed.text
        visible = {item["kb_id"] for item in listed.json()["items"]}
        assert created["plain"]["kb_id"] in visible
        assert created["conf"]["kb_id"] not in visible
        assert created["private"]["kb_id"] not in visible

        plain_docs = await user_http.get(public_plain + "/documents", params={"limit": 20})
        assert plain_docs.status_code == 200
        assert docs["plain"] in {item["kb_document_id"] for item in plain_docs.json()["items"]}
        assert (await user_http.get(public_plain + "/documents/" + docs["plain"])).status_code == 200
        assert (await user_http.get(
            ASSET_ROOT + "/" + assets["plain"], params={"kb_id": created["plain"]["kb_id"]}
        )).status_code == 200
        assert (await user_http.get(public_conf)).status_code == 404

        granted = await super_http.patch(
            USERS + "/" + str(user.user_id),
            json={
                "can_view_confidential": True,
                "expected_can_view_confidential": False,
            },
        )
        assert granted.status_code == 200, granted.text

        listed = await user_http.get(ROOT, params={"limit": 100})
        visible = {item["kb_id"] for item in listed.json()["items"]}
        assert created["conf"]["kb_id"] in visible
        assert created["private"]["kb_id"] not in visible
        assert (await user_http.get(public_conf)).status_code == 200
        assert (await super_http.get(public_conf + "/members")).json() == []

        conf_docs = await user_http.get(
            public_conf + "/documents", params={"limit": 20}
        )
        assert conf_docs.status_code == 200
        assert docs["conf"] in {item["kb_document_id"] for item in conf_docs.json()["items"]}
        assert (await user_http.get(public_conf + "/documents/" + docs["conf"])).status_code == 200
        assert (await user_http.get(
            ASSET_ROOT + "/" + assets["conf"], params={"kb_id": created["conf"]["kb_id"]}
        )).status_code == 200

        assert (await user_http.get(private_conf)).status_code == 404
        assert (await user_http.get(private_conf + "/documents", params={"limit": 20})).status_code == 404
        assert (await user_http.patch(
            public_conf, json={"rev": 1, "state": "archived"}
        )).status_code in (403, 404)

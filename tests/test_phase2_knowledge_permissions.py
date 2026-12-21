"""Phase 2 knowledge-base creation, visibility, membership and link lifecycle."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import secrets
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import document_management as document_api
from app.api import authentication as authentication_api
from app.api import knowledge as knowledge_api
from app.api import private_assets as private_assets_api
from app.db import bootstrap_runtime as runtime
from app.db import bootstrap_v5 as v5
from app.db.bootstrap_store import Candidate
from app.models.knowledge import KBDocument, KnowledgeBase as KB
from app.services import user_admin
from app.services.authorization import ResourcePredicates
from tests.test_v5_assets import store  # noqa: F401 - pytest fixture
from tests.test_v5_identity import HEADERS
from tests.test_v5_user_admin import (
    context_for,
    create_account,
    ensure_super_admin,
    signed_in,
)

KNOWLEDGE = "/api/v1/knowledge"
DOCUMENTS = "/api/v1/v5/documents"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE", "")
        if not database.startswith("cdp_v5_phase2_"):
            pytest.skip("Requires dedicated Phase 2 integration database")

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

            @event.listens_for(engine.sync_engine, "connect")
            def timeouts(connection, _):
                async def check_target(raw):
                    identity = await raw.fetchrow(
                        "SELECT current_database(),current_user,session_user"
                    )
                    assert tuple(identity) == (database, v5.V5_APP, v5.V5_APP)
                    await raw.execute("SET lock_timeout='3s'; SET statement_timeout='10s'")

                connection.run_async(check_target)

            try:
                async with engine.connect() as connection:
                    assert await connection.scalar(
                        text("SELECT current_database()")
                    ) == database
                factory = async_sessionmaker(
                    engine, expire_on_commit=False, autoflush=False
                )
                await test(factory, *args, **kwargs)
            finally:
                await engine.dispose()

        asyncio.run(asyncio.wait_for(execute(), 50))

    signature = inspect.signature(test)
    run.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[1:]
    )
    return run


@asynccontextmanager
async def kb_signed_in(factory, storage, employee_id, secret):
    authentication_api._window = authentication_api.LoginWindow()
    async with signed_in(factory, employee_id, secret) as http:
        app = http._transport.app
        app.include_router(knowledge_api.router, prefix="/api/v1")
        app.include_router(document_api.router, prefix="/api/v1")
        app.dependency_overrides[private_assets_api.storage] = lambda: storage
        http.headers.update(HEADERS)
        yield http


async def set_confidential(factory, user_id, value=True):
    async with factory.begin() as db:
        await db.execute(
            text(
                "UPDATE user_accounts SET can_view_confidential=:value "
                "WHERE user_id=:user"
            ),
            {"value": value, "user": user_id},
        )


async def disable_account(factory, user_id):
    async with factory.begin() as db:
        await db.execute(
            text("UPDATE principals SET status='disabled' WHERE principal_id=:user"),
            {"user": user_id},
        )
        await db.execute(
            text("UPDATE user_accounts SET status='DISABLED' WHERE user_id=:user"),
            {"user": user_id},
        )


async def create_kb(http, name, visibility, confidential):
    response = await http.post(
        KNOWLEDGE,
        json={
            "name": name,
            "visibility": visibility,
            "confidentiality": confidential,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


async def list_page(http, query=None):
    params = {"limit": 100, "offset": 0}
    if query:
        params["q"] = query
    response = await http.get(KNOWLEDGE, params=params)
    assert response.status_code == 200, response.text
    return response.json()


async def kb_rev(http, kb_id):
    response = await http.get(f"{KNOWLEDGE}/{kb_id}")
    assert response.status_code == 200, response.text
    return response.json()["rev"]


async def membership_actions(factory, kb_id, user_id):
    async with factory() as db:
        rows = (await db.execute(
            text(
                "SELECT action FROM resource_grants "
                "WHERE kb_id=:kb AND grantee_id=:user AND effect='allow' "
                "AND revoked_at IS NULL ORDER BY action"
            ),
            {"kb": kb_id, "user": user_id},
        )).scalars().all()
        return sorted(rows)


async def invite(http, kb_id, user_id, *, actions=("view",), expected=200):
    response = await http.put(
        f"{KNOWLEDGE}/{kb_id}/members/{user_id}",
        json={"rev": await kb_rev(http, kb_id), "actions": list(actions)},
    )
    assert response.status_code == expected, response.text
    return response


async def batch_add(http, kb_id, user_ids, *, expected=200):
    response = await http.post(
        f"{KNOWLEDGE}/{kb_id}/members/batch",
        json={
            "rev": await kb_rev(http, kb_id),
            "user_ids": [str(user_id) for user_id in user_ids],
        },
    )
    assert response.status_code == expected, response.text
    return response


async def active_member_grant_count(factory, kb_id, user_id):
    async with factory() as db:
        return await db.scalar(text("""
            SELECT count(*) FROM resource_grants
             WHERE kb_id=:kb AND grantee_id=:user
               AND action IN ('view','add') AND effect='allow'
               AND revoked_at IS NULL
               AND (expiry IS NULL OR expiry>clock_timestamp())
        """), {"kb": kb_id, "user": user_id})


async def seed_document(factory, owner_id, *kb_ids, name="phase2-document.pdf"):
    document_id, processing_id, source_id = uuid4(), uuid4(), uuid4()
    object_id, content_id = uuid4(), uuid4()
    digest = secrets.token_bytes(32)
    async with factory.begin() as db:
        generation = await db.scalar(text("SELECT nextval('storage_generation')"))
        await db.execute(text("""
            INSERT INTO stored_objects(
                object_id,generation,backend,object_key,object_version,
                checksum,size,state
            ) VALUES(
                :object,:generation,'local',:key,'v1',:digest,1,'live'
            )
        """), {
            "object": object_id,
            "generation": generation,
            "key": f"phase2/{object_id.hex}",
            "digest": digest,
        })
        await db.execute(text("""
            INSERT INTO contents(
                content_id,domain,sha256,size,object_id,generation,state
            ) VALUES(
                :content,'phase2-test',:digest,1,:object,:generation,'verified'
            )
        """), {
            "content": content_id,
            "digest": digest,
            "object": object_id,
            "generation": generation,
        })
        await db.execute(text("""
            INSERT INTO kb_documents(
                kb_document_id,kb_id,content_id,creator_id,name,confidential,state,metadata
            ) VALUES(
                :processing,:kb,:content,:owner,:name,false,'active','{}'::jsonb
            )
        """), {
            "processing": processing_id,
            "kb": kb_ids[0],
            "content": content_id,
            "owner": owner_id,
            "name": name,
        })
        await db.execute(text("""
            INSERT INTO v5_documents(
                document_id,processing_doc_id,owner_id,name,extension,mime_type,
                size_bytes,sha256,latest_source_revision,state,confidential
            ) VALUES(
                :document,:processing,:owner,:name,'pdf','application/pdf',
                1,:digest,1,'active',false
            )
        """), {
            "document": document_id,
            "processing": processing_id,
            "owner": owner_id,
            "name": name,
            "digest": digest,
        })
        await db.execute(text("""
            INSERT INTO v5_document_source_versions(
                source_version_id,document_id,processing_doc_id,revision,content_id,filename,
                extension,mime_type,size_bytes,sha256,state,created_by,target_stage
            ) VALUES(
                :source,:document,:processing,1,:content,:name,'pdf','application/pdf',
                1,:digest,'active',:owner,'UPLOAD'
            )
        """), {
            "source": source_id,
            "document": document_id,
            "processing": processing_id,
            "content": content_id,
            "name": name,
            "digest": digest,
            "owner": owner_id,
        })
        await db.execute(text("""
            UPDATE v5_documents SET current_source_version_id=:source
             WHERE document_id=:document
        """), {"source": source_id, "document": document_id})
        for kb_id in kb_ids:
            await db.execute(text("""
                INSERT INTO v5_document_kb_links(
                    document_id,kb_id,added_by,state
                ) VALUES(:document,:kb,:owner,'active')
            """), {
                "document": document_id,
                "kb": kb_id,
                "owner": owner_id,
            })
    return document_id, source_id


async def preserved(factory, document_id, source_id):
    async with factory() as db:
        return tuple((await db.execute(text("""
            SELECT
                (SELECT count(*) FROM v5_documents
                  WHERE document_id=:document AND state='active'),
                (SELECT count(*) FROM v5_document_source_versions
                  WHERE source_version_id=:source),
                (SELECT count(*) FROM contents
                  WHERE content_id=(
                      SELECT content_id FROM v5_document_source_versions
                       WHERE source_version_id=:source
                  ))
        """), {"document": document_id, "source": source_id})).one())


@integration
async def test_creation_matrix_and_automatic_private_memberships(factory, store):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    normal_admin, normal_admin_secret = await create_account(
        factory, super_id, "p2-nadmin", role="ADMIN"
    )
    confidential_admin, confidential_admin_secret = await create_account(
        factory, super_id, "p2-cadmin", role="ADMIN"
    )
    await set_confidential(factory, confidential_admin.user_id)
    ordinary_user, ordinary_user_secret = await create_account(
        factory, super_id, "p2-user"
    )

    async with kb_signed_in(
        factory, store, ordinary_user.employee_id, ordinary_user_secret
    ) as user_http:
        denied = await user_http.post(
            KNOWLEDGE,
            json={
                "name": f"user-{uuid4().hex}",
                "visibility": "private",
                "confidentiality": False,
            },
        )
        assert denied.status_code == 403

    async with kb_signed_in(
        factory, store, normal_admin.employee_id, normal_admin_secret
    ) as admin_http:
        ordinary = await create_kb(
            admin_http, f"admin-ordinary-{uuid4().hex}", "private", False
        )
        assert await membership_actions(
            factory, ordinary["kb_id"], normal_admin.user_id
        ) == ["add", "view"]
        assert await membership_actions(factory, ordinary["kb_id"], super_id) == [
            "add",
            "view",
        ]
        for visibility, confidential in (
            ("private", True),
            ("public", False),
            ("public", True),
        ):
            response = await admin_http.post(
                KNOWLEDGE,
                json={
                    "name": f"denied-{uuid4().hex}",
                    "visibility": visibility,
                    "confidentiality": confidential,
                },
            )
            assert response.status_code == 403
        tampered = await admin_http.post(
            KNOWLEDGE,
            json={
                "name": f"tampered-{uuid4().hex}",
                "visibility": "public",
                "confidentiality": False,
                "role": "SUPER_ADMIN",
            },
        )
        assert tampered.status_code == 400

    async with kb_signed_in(
        factory,
        store,
        confidential_admin.employee_id,
        confidential_admin_secret,
    ) as confidential_http:
        confidential = await create_kb(
            confidential_http,
            f"admin-confidential-{uuid4().hex}",
            "private",
            True,
        )
        assert await membership_actions(
            factory, confidential["kb_id"], confidential_admin.user_id
        ) == ["add", "view"]
        assert await membership_actions(factory, confidential["kb_id"], super_id) == [
            "add",
            "view",
        ]

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        for visibility in ("private", "public"):
            for confidential in (False, True):
                created = await create_kb(
                    super_http,
                    f"sa-{visibility}-{confidential}-{uuid4().hex}",
                    visibility,
                    confidential,
                )
                actions = await membership_actions(
                    factory, created["kb_id"], super_id
                )
                assert actions == (["add", "view"] if visibility == "private" else [])


@integration
async def test_visibility_pagination_membership_and_account_cleanup(factory, store):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    normal_admin, normal_admin_secret = await create_account(
        factory, super_id, "p2-owner-admin", role="ADMIN"
    )
    other_admin, other_admin_secret = await create_account(
        factory, super_id, "p2-other-admin", role="ADMIN"
    )
    confidential_user, confidential_user_secret = await create_account(
        factory, super_id, "p2-conf-user"
    )
    ordinary_user, ordinary_user_secret = await create_account(
        factory, super_id, "p2-plain-user"
    )
    cleanup_user, _ = await create_account(factory, super_id, "p2-cleanup")
    disabled_user, _ = await create_account(factory, super_id, "p2-disabled")
    deleted_user, _ = await create_account(factory, super_id, "p2-deleted")
    await set_confidential(factory, confidential_user.user_id)
    await disable_account(factory, disabled_user.user_id)
    super_context = await context_for(factory, super_id)
    async with factory() as db:
        await user_admin.delete_user(db, super_context, deleted_user.user_id)

    async with kb_signed_in(
        factory, store, normal_admin.employee_id, normal_admin_secret
    ) as admin_http:
        private_ordinary = await create_kb(
            admin_http, f"private-ordinary-{uuid4().hex}", "private", False
        )
        private_id = private_ordinary["kb_id"]
        await invite(admin_http, private_id, ordinary_user.user_id)
        await invite(admin_http, private_id, other_admin.user_id)
        await invite(admin_http, private_id, cleanup_user.user_id)
        await invite(admin_http, private_id, ordinary_user.user_id, expected=409)
        await invite(admin_http, private_id, disabled_user.user_id, expected=409)
        await invite(admin_http, private_id, deleted_user.user_id, expected=409)
        legacy_grant = await admin_http.put(
            f"{KNOWLEDGE}/grants/kb_id/{private_id}/{ordinary_user.user_id}",
            json={
                "rev": await kb_rev(admin_http, private_id),
                "action": "view",
                "effect": "allow",
            },
        )
        assert legacy_grant.status_code == 403, legacy_grant.text

        options = await admin_http.get(
            f"{KNOWLEDGE}/{private_id}/member-options"
        )
        assert options.status_code == 200
        option_ids = {item["user_id"] for item in options.json()["items"]}
        assert str(other_admin.user_id) not in option_ids
        assert str(disabled_user.user_id) not in option_ids
        assert str(deleted_user.user_id) not in option_ids

    async with kb_signed_in(
        factory, store, ordinary_user.employee_id, ordinary_user_secret
    ) as user_http:
        members = await user_http.get(f"{KNOWLEDGE}/{private_id}/members")
        assert members.status_code == 200, members.text
        by_id = {item["grantee_id"]: item for item in members.json()}
        assert by_id[str(normal_admin.user_id)]["role"] == "ADMIN"
        assert by_id[str(ordinary_user.user_id)]["role"] == "USER"
        assert by_id[str(super_id)]["system_managed"] is True
        visible_private = await list_page(user_http, private_ordinary["name"])
        assert visible_private["total"] == 1
        assert await invite(
            user_http, private_id, confidential_user.user_id, expected=403
        )
        assert await invite(
            user_http, private_id, ordinary_user.user_id, actions=(), expected=403
        )

    async with kb_signed_in(
        factory, store, normal_admin.employee_id, normal_admin_secret
    ) as admin_http:
        assert await invite(
            admin_http,
            private_id,
            other_admin.user_id,
            actions=(),
            expected=403,
        )
        assert await invite(
            admin_http, private_id, super_id, actions=(), expected=403
        )
        assert await invite(
            admin_http,
            private_id,
            ordinary_user.user_id,
            actions=(),
            expected=200,
        )

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        assert await invite(
            super_http,
            private_id,
            other_admin.user_id,
            actions=(),
            expected=200,
        )
        assert await invite(
            super_http, private_id, super_id, actions=(), expected=403
        )

    async with factory() as db:
        await user_admin.delete_user(db, super_context, cleanup_user.user_id)
        rows = (await db.execute(text("""
            SELECT revoked_at FROM resource_grants
             WHERE kb_id=:kb AND grantee_id=:user
               AND action IN ('view','add')
        """), {"kb": private_id, "user": cleanup_user.user_id})).scalars().all()
        assert len(rows) == 2 and all(value is not None for value in rows)

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        public_ordinary = await create_kb(
            super_http, f"public-ordinary-{uuid4().hex}", "public", False
        )
        public_confidential = await create_kb(
            super_http, f"public-confidential-{uuid4().hex}", "public", True
        )
        private_confidential = await create_kb(
            super_http, f"private-confidential-{uuid4().hex}", "private", True
        )
        assert await invite(
            super_http,
            private_confidential["kb_id"],
            ordinary_user.user_id,
            expected=403,
        )
        confidential_options = await super_http.get(
            f"{KNOWLEDGE}/{private_confidential['kb_id']}/member-options"
        )
        assert confidential_options.status_code == 200
        assert str(ordinary_user.user_id) not in {
            item["user_id"] for item in confidential_options.json()["items"]
        }
        await invite(
            super_http,
            private_confidential["kb_id"],
            confidential_user.user_id,
        )

    async with kb_signed_in(
        factory, store, confidential_user.employee_id, confidential_user_secret
    ) as confidential_http:
        visible = await list_page(confidential_http)
        visible_ids = {item["kb_id"] for item in visible["items"]}
        assert public_confidential["kb_id"] in visible_ids
        assert private_confidential["kb_id"] in visible_ids

    async with factory() as db:
        await user_admin.set_confidential_permission(
            db,
            super_context,
            confidential_user.user_id,
            granted=False,
            expected=True,
        )

    async with kb_signed_in(
        factory, store, confidential_user.employee_id, confidential_user_secret
    ) as confidential_http:
        hidden_public = await list_page(
            confidential_http, public_confidential["name"]
        )
        hidden_private = await list_page(
            confidential_http, private_confidential["name"]
        )
        assert hidden_public["total"] == 0 and hidden_public["items"] == []
        assert hidden_private["total"] == 0 and hidden_private["items"] == []

    async with kb_signed_in(
        factory, store, normal_admin.employee_id, normal_admin_secret
    ) as ordinary_http:
        visible = await list_page(ordinary_http, private_ordinary["name"])
        assert visible["total"] == 1
        assert visible["items"][0]["document_count"] == 0
        hidden = await list_page(
            ordinary_http, private_confidential["name"]
        )
        assert hidden["total"] == 0 and hidden["items"] == []


@integration
async def test_document_link_removal_and_kb_deletion_preserve_shared_document(
    factory, store
):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    admin, admin_secret = await create_account(
        factory, super_id, "p2-link-admin", role="ADMIN"
    )
    user, user_secret = await create_account(factory, super_id, "p2-link-user")

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http, kb_signed_in(
        factory, store, admin.employee_id, admin_secret
    ) as admin_http:
        public_kb = await create_kb(
            super_http, f"link-public-{uuid4().hex}", "public", False
        )
        private_kb = await create_kb(
            admin_http, f"link-private-{uuid4().hex}", "private", False
        )
        document_id, source_id = await seed_document(
            factory,
            super_id,
            public_kb["kb_id"],
            private_kb["kb_id"],
            name=f"shared-{uuid4().hex}.pdf",
        )
        async with factory() as db:
            processing_id = await db.scalar(text("""
                SELECT processing_doc_id FROM v5_documents
                 WHERE document_id=:document
            """), {"document": document_id})
            assert await db.scalar(select(KBDocument.kb_document_id).where(
                KBDocument.kb_document_id == processing_id,
                ResourcePredicates(admin.user_id).document("delete"),
            )) == processing_id
            assert await db.scalar(select(KBDocument.kb_document_id).where(
                KBDocument.kb_document_id == processing_id,
                ResourcePredicates(user.user_id).document("delete"),
            )) is None
        counted = await list_page(admin_http, private_kb["name"])
        assert counted["items"][0]["document_count"] == 1

        removed = await admin_http.delete(
            f"{DOCUMENTS}/{document_id}/kb/{public_kb['kb_id']}"
        )
        assert removed.status_code == 204, removed.text
        assert await preserved(factory, document_id, source_id) == (1, 1, 1)
        async with factory() as db:
            states = dict((await db.execute(text("""
                SELECT kb_id::text,state FROM v5_document_kb_links
                 WHERE document_id=:document
            """), {"document": document_id})).all())
        assert states[str(public_kb["kb_id"])] == "removing"
        assert states[str(private_kb["kb_id"])] == "active"

        denied_delete = await admin_http.request(
            "DELETE",
            f"{KNOWLEDGE}/{public_kb['kb_id']}",
            json={"rev": await kb_rev(admin_http, public_kb["kb_id"])},
        )
        assert denied_delete.status_code == 403

        private_removed = await admin_http.delete(
            f"{DOCUMENTS}/{document_id}/kb/{private_kb['kb_id']}"
        )
        assert private_removed.status_code == 204
        assert await preserved(factory, document_id, source_id) == (1, 1, 1)
        async with factory() as db:
            active_links = await db.scalar(text("""
                SELECT count(*) FROM v5_document_kb_links
                 WHERE document_id=:document AND state='active'
            """), {"document": document_id})
        assert active_links == 0

        private_only, private_source = await seed_document(
            factory,
            super_id,
            private_kb["kb_id"],
            name=f"private-only-{uuid4().hex}.pdf",
        )
        private_deleted = await admin_http.request(
            "DELETE",
            f"{KNOWLEDGE}/{private_kb['kb_id']}",
            json={"rev": await kb_rev(admin_http, private_kb["kb_id"])},
        )
        assert private_deleted.status_code == 200, private_deleted.text
        assert private_deleted.json()["state"] == "gone"
        assert await preserved(
            factory, private_only, private_source
        ) == (1, 1, 1)

    async with kb_signed_in(
        factory, store, user.employee_id, user_secret
    ) as user_http:
        denied = await user_http.delete(
            f"{DOCUMENTS}/{document_id}/kb/{public_kb['kb_id']}"
        )
        assert denied.status_code == 404
        assert await preserved(factory, document_id, source_id) == (1, 1, 1)

    second_document, second_source = await seed_document(
        factory,
        super_id,
        public_kb["kb_id"],
        name=f"public-only-{uuid4().hex}.pdf",
    )
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        deleted = await super_http.request(
            "DELETE",
            f"{KNOWLEDGE}/{public_kb['kb_id']}",
            json={"rev": await kb_rev(super_http, public_kb["kb_id"])},
        )
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["state"] == "gone"
        assert await preserved(factory, second_document, second_source) == (1, 1, 1)
        async with factory() as db:
            state = await db.scalar(text("""
                SELECT state FROM v5_document_kb_links
                 WHERE document_id=:document AND kb_id=:kb
            """), {
                "document": second_document,
                "kb": public_kb["kb_id"],
            })
        assert state == "removing"


@integration
async def test_private_kb_membership_isolation_hotfix(factory, store):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    admin_a, admin_a_secret = await create_account(
        factory, super_id, "p2h-admin-a", role="ADMIN"
    )
    admin_b, admin_b_secret = await create_account(
        factory, super_id, "p2h-admin-b", role="ADMIN"
    )
    confidential_admin, confidential_admin_secret = await create_account(
        factory, super_id, "p2h-conf-admin", role="ADMIN"
    )
    user_a, user_a_secret = await create_account(
        factory, super_id, "p2h-user-a"
    )
    user_b, user_b_secret = await create_account(
        factory, super_id, "p2h-user-b"
    )
    await set_confidential(factory, confidential_admin.user_id)
    super_context = await context_for(factory, super_id)

    # Give both ADMIN accounts memberships in unrelated Private KBs. This is
    # the condition that exposed the uncorrelated "any KB grant" bug.
    async with kb_signed_in(
        factory, store, admin_a.employee_id, admin_a_secret
    ) as admin_a_http:
        admin_a_private = await create_kb(
            admin_a_http, f"hotfix-admin-a-{uuid4().hex}", "private", False
        )
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{admin_a_private['kb_id']}"
        )).status_code == 200
    async with kb_signed_in(
        factory, store, admin_b.employee_id, admin_b_secret
    ) as admin_b_http:
        admin_b_private = await create_kb(
            admin_b_http, f"hotfix-admin-b-{uuid4().hex}", "private", False
        )
        assert (await admin_b_http.get(
            f"{KNOWLEDGE}/{admin_b_private['kb_id']}"
        )).status_code == 200

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        target = await create_kb(
            super_http, f"hotfix-sa-private-{uuid4().hex}", "private", False
        )
        public_ordinary = await create_kb(
            super_http, f"hotfix-public-ordinary-{uuid4().hex}", "public", False
        )
        public_confidential = await create_kb(
            super_http, f"hotfix-public-confidential-{uuid4().hex}", "public", True
        )
        confidential_private = await create_kb(
            super_http, f"hotfix-conf-private-{uuid4().hex}", "private", True
        )
        denied_confidential_invite = await super_http.put(
            f"{KNOWLEDGE}/{confidential_private['kb_id']}/members/{admin_b.user_id}",
            json={
                "rev": await kb_rev(super_http, confidential_private["kb_id"]),
                "actions": ["view"],
            },
        )
        assert denied_confidential_invite.status_code == 403
        await invite(
            super_http,
            confidential_private["kb_id"],
            confidential_admin.user_id,
        )

    # Case A + G: SA's Private KB has no grant for either ADMIN. Membership in
    # a different Private KB must not make the target visible.
    async with kb_signed_in(
        factory, store, admin_a.employee_id, admin_a_secret
    ) as admin_a_http:
        hidden = await list_page(admin_a_http, target["name"])
        assert hidden == {"items": [], "total": 0}
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}"
        )).status_code == 404
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}/documents",
            params={"limit": 10, "offset": 0},
        )).status_code == 404
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}/members"
        )).status_code == 404
        legacy = await admin_a_http.put(
            f"{KNOWLEDGE}/grants/kb_id/{target['kb_id']}/{admin_a.user_id}",
            json={
                "rev": target["rev"],
                "action": "view",
                "effect": "allow",
            },
        )
        assert legacy.status_code == 403
        public_visible = await list_page(
            admin_a_http, public_ordinary["name"]
        )
        assert public_visible["total"] == 1
        assert (await list_page(
            admin_a_http, public_confidential["name"]
        ))["total"] == 0
        async with factory() as db:
            assert await db.scalar(
                select(KB.kb_id).where(
                    KB.kb_id == UUID(public_ordinary["kb_id"]),
                    ResourcePredicates(admin_a.user_id).library("add"),
                )
            ) == UUID(public_ordinary["kb_id"])

    async with kb_signed_in(
        factory, store, admin_b.employee_id, admin_b_secret
    ) as admin_b_http:
        assert (await list_page(
            admin_b_http, target["name"]
        ))["total"] == 0
        assert (await list_page(
            admin_b_http, admin_a_private["name"]
        ))["total"] == 0
        assert (await admin_b_http.get(
            f"{KNOWLEDGE}/{admin_a_private['kb_id']}"
        )).status_code == 404

    async with kb_signed_in(
        factory, store, user_a.employee_id, user_a_secret
    ) as user_a_http:
        assert (await list_page(
            user_a_http, public_ordinary["name"]
        ))["total"] == 1
        assert (await list_page(
            user_a_http, public_confidential["name"]
        ))["total"] == 0
        assert (await list_page(
            user_a_http, target["name"]
        ))["total"] == 0
        assert (await list_page(
            user_a_http, admin_a_private["name"]
        ))["total"] == 0

    async with kb_signed_in(
        factory, store, user_b.employee_id, user_b_secret
    ) as user_b_http:
        assert (await list_page(
            user_b_http, admin_a_private["name"]
        ))["total"] == 0

    # Case B: invitation grants visibility and management immediately.
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        await invite(super_http, target["kb_id"], admin_a.user_id)

    async with kb_signed_in(
        factory, store, admin_a.employee_id, admin_a_secret
    ) as admin_a_http:
        assert (await list_page(
            admin_a_http, target["name"]
        ))["total"] == 1
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}"
        )).status_code == 200
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}/documents",
            params={"limit": 10, "offset": 0},
        )).status_code == 200
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}/members"
        )).status_code == 200
        await invite(admin_a_http, target["kb_id"], user_a.user_id)

    # Case C: removal revokes the same session and subsequent logins.
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        await invite(
            super_http, target["kb_id"], admin_a.user_id, actions=()
        )
    async with kb_signed_in(
        factory, store, admin_a.employee_id, admin_a_secret
    ) as admin_a_http:
        assert (await list_page(
            admin_a_http, target["name"]
        ))["total"] == 0
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}"
        )).status_code == 404
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}/documents",
            params={"limit": 10, "offset": 0},
        )).status_code == 404
        assert (await admin_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}/members"
        )).status_code == 404
        denied_mutation = await admin_a_http.put(
            f"{KNOWLEDGE}/{target['kb_id']}/members/{user_b.user_id}",
            json={"rev": target["rev"], "actions": ["view"]},
        )
        assert denied_mutation.status_code == 404

    # The remaining USER member and SA still retain access after ADMIN removal.
    async with kb_signed_in(
        factory, store, user_a.employee_id, user_a_secret
    ) as user_a_http, kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        assert (await user_a_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}"
        )).status_code == 200
        assert (await super_http.get(
            f"{KNOWLEDGE}/{target['kb_id']}"
        )).status_code == 200
        assert (await list_page(
            super_http, confidential_private["name"]
        ))["total"] == 1

    # Case F: revoking global confidentiality removes access even while the
    # membership Grant remains active.
    async with kb_signed_in(
        factory,
        store,
        confidential_admin.employee_id,
        confidential_admin_secret,
    ) as confidential_http:
        assert (await list_page(
            confidential_http, confidential_private["name"]
        ))["total"] == 1
        assert (await list_page(
            confidential_http, public_confidential["name"]
        ))["total"] == 1
        assert (await confidential_http.get(
            f"{KNOWLEDGE}/{confidential_private['kb_id']}"
        )).status_code == 200

    async with factory() as db:
        await user_admin.set_confidential_permission(
            db,
            super_context,
            confidential_admin.user_id,
            granted=False,
            expected=True,
        )
        active_membership = await db.scalar(text("""
            SELECT count(*) FROM resource_grants
             WHERE kb_id=:kb AND grantee_id=:user AND action='view'
               AND effect='allow' AND revoked_at IS NULL
               AND (expiry IS NULL OR expiry>clock_timestamp())
        """), {
            "kb": confidential_private["kb_id"],
            "user": confidential_admin.user_id,
        })
        assert active_membership == 1

    async with kb_signed_in(
        factory,
        store,
        confidential_admin.employee_id,
        confidential_admin_secret,
    ) as confidential_http:
        assert (await list_page(
            confidential_http, confidential_private["name"]
        )) == {"items": [], "total": 0}
        assert (await list_page(
            confidential_http, public_confidential["name"]
        )) == {"items": [], "total": 0}
        assert (await confidential_http.get(
            f"{KNOWLEDGE}/{confidential_private['kb_id']}"
        )).status_code == 404
        assert (await confidential_http.get(
            f"{KNOWLEDGE}/{confidential_private['kb_id']}/documents",
            params={"limit": 10, "offset": 0},
        )).status_code == 404
        assert (await confidential_http.get(
            f"{KNOWLEDGE}/{confidential_private['kb_id']}/members"
        )).status_code == 404


@integration
async def test_private_classification_and_visibility_conversion_transactions(
    factory, store
):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    qualified_admin, qualified_admin_secret = await create_account(
        factory, super_id, "p2u-qualified-admin", role="ADMIN"
    )
    plain_admin, plain_admin_secret = await create_account(
        factory, super_id, "p2u-plain-admin", role="ADMIN"
    )
    qualified_user, qualified_user_secret = await create_account(
        factory, super_id, "p2u-qualified-user"
    )
    plain_user, _ = await create_account(factory, super_id, "p2u-plain-user")
    await set_confidential(factory, qualified_admin.user_id)
    await set_confidential(factory, qualified_user.user_id)

    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as qualified_http:
        ordinary = await create_kb(
            qualified_http, f"convert-ordinary-{uuid4().hex}", "private", False
        )
        for member_id in (
            plain_admin.user_id,
            plain_user.user_id,
            qualified_user.user_id,
        ):
            await invite(qualified_http, ordinary["kb_id"], member_id)

    async with kb_signed_in(
        factory, store, plain_admin.employee_id, plain_admin_secret
    ) as plain_http:
        denied_upgrade = await plain_http.patch(
            f"{KNOWLEDGE}/{ordinary['kb_id']}",
            json={
                "rev": await kb_rev(plain_http, ordinary["kb_id"]),
                "confidentiality": True,
            },
        )
        assert denied_upgrade.status_code == 403

    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as qualified_http:
        upgraded = await qualified_http.patch(
            f"{KNOWLEDGE}/{ordinary['kb_id']}",
            json={
                "rev": await kb_rev(qualified_http, ordinary["kb_id"]),
                "confidentiality": True,
            },
        )
        assert upgraded.status_code == 200, upgraded.text
        assert upgraded.json()["confidentiality"] is True

    assert await active_member_grant_count(
        factory, ordinary["kb_id"], qualified_user.user_id
    ) == 2
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], qualified_admin.user_id
    ) == 2
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], plain_user.user_id
    ) == 0
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], plain_admin.user_id
    ) == 0

    async with kb_signed_in(
        factory, store, qualified_user.employee_id, qualified_user_secret
    ) as qualified_user_http:
        assert (await list_page(
            qualified_user_http, ordinary["name"]
        ))["total"] == 1

    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as qualified_http:
        downgraded = await qualified_http.patch(
            f"{KNOWLEDGE}/{ordinary['kb_id']}",
            json={
                "rev": await kb_rev(qualified_http, ordinary["kb_id"]),
                "confidentiality": False,
            },
        )
        assert downgraded.status_code == 200, downgraded.text
        assert downgraded.json()["confidentiality"] is False

    # Downgrade does not restore members removed by the earlier upgrade.
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], plain_user.user_id
    ) == 0
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], plain_admin.user_id
    ) == 0

    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as qualified_http:
        await invite(qualified_http, ordinary["kb_id"], plain_admin.user_id)
    async with kb_signed_in(
        factory, store, plain_admin.employee_id, plain_admin_secret
    ) as plain_http:
        still_denied = await plain_http.patch(
            f"{KNOWLEDGE}/{ordinary['kb_id']}",
            json={
                "rev": await kb_rev(plain_http, ordinary["kb_id"]),
                "confidentiality": True,
            },
        )
        assert still_denied.status_code == 403

    # SA visibility conversion clears memberships and preserves linked Documents.
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        private_kb = await create_kb(
            super_http, f"convert-visibility-{uuid4().hex}", "private", False
        )
        await invite(super_http, private_kb["kb_id"], plain_admin.user_id)
        await invite(super_http, private_kb["kb_id"], plain_user.user_id)
    document_id, source_id = await seed_document(
        factory,
        super_id,
        private_kb["kb_id"],
        name=f"conversion-document-{uuid4().hex}.pdf",
    )
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        to_public = await super_http.patch(
            f"{KNOWLEDGE}/{private_kb['kb_id']}",
            json={
                "rev": await kb_rev(super_http, private_kb["kb_id"]),
                "visibility": "public",
            },
        )
        assert to_public.status_code == 200, to_public.text
        assert to_public.json()["visibility"] == "public"
        assert await active_member_grant_count(
            factory, private_kb["kb_id"], super_id
        ) == 0
        assert await active_member_grant_count(
            factory, private_kb["kb_id"], plain_user.user_id
        ) == 0
        assert await preserved(factory, document_id, source_id) == (1, 1, 1)
        async with factory() as db:
            link_state = await db.scalar(text("""
                SELECT state FROM v5_document_kb_links
                 WHERE document_id=:document AND kb_id=:kb
            """), {
                "document": document_id,
                "kb": private_kb["kb_id"],
            })
        assert link_state == "active"

        back_to_private = await super_http.patch(
            f"{KNOWLEDGE}/{private_kb['kb_id']}",
            json={
                "rev": await kb_rev(super_http, private_kb["kb_id"]),
                "visibility": "private",
            },
        )
        assert back_to_private.status_code == 200, back_to_private.text
        assert back_to_private.json()["visibility"] == "private"
        assert await active_member_grant_count(
            factory, private_kb["kb_id"], plain_user.user_id
        ) == 0
        assert await active_member_grant_count(
            factory, private_kb["kb_id"], super_id
        ) == 2
        assert await preserved(factory, document_id, source_id) == (1, 1, 1)


@integration
async def test_conversion_conflicts_on_busy_member_and_rolls_back(factory, store):
    super_id, employee, secret = await ensure_super_admin(factory)
    member, _ = await create_account(factory, super_id, "p2-busy-member")
    async with kb_signed_in(factory, store, employee, secret) as http:
        kb = await create_kb(http, f"busy-{uuid4().hex}", "private", False)
        kb_id = kb["kb_id"]
        await invite(http, kb_id, member.user_id)
        rev = await kb_rev(http, kb_id)
        change = {"rev": rev, "confidentiality": True}
        # Hold the principal lock taken by a concurrent authenticated request.
        async with factory.begin() as busy:
            locked = await busy.scalar(
                text("SELECT principal_id FROM principals WHERE principal_id=:id FOR UPDATE"),
                {"id": member.user_id},
            )
            assert locked == member.user_id
            result = await http.patch(f"{KNOWLEDGE}/{kb_id}", json=change)
            assert result.status_code == 409, result.text
            assert result.json()["detail"] == "REQUEST_CONFLICT"
        assert await kb_rev(http, kb_id) == rev
        assert await active_member_grant_count(factory, kb_id, member.user_id) == 2
        retry = await http.patch(f"{KNOWLEDGE}/{kb_id}", json=change)
        assert retry.status_code == 200, retry.text
        assert await active_member_grant_count(factory, kb_id, member.user_id) == 0


@integration
async def test_batch_membership_atomicity_undo_and_concurrent_conversion(factory, store):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    qualified_admin, qualified_admin_secret = await create_account(
        factory, super_id, "p2u-batch-admin", role="ADMIN"
    )
    other_admin, other_admin_secret = await create_account(
        factory, super_id, "p2u-undo-admin", role="ADMIN"
    )
    users = []
    for index in range(1, 6):
        account_view, account_secret = await create_account(
            factory, super_id, f"p2u-batch-user-{index}"
        )
        users.append((account_view, account_secret))
    disabled_user, _ = await create_account(factory, super_id, "p2u-disabled")
    qualified_user, qualified_user_secret = await create_account(
        factory, super_id, "p2u-qualified-batch"
    )
    await set_confidential(factory, qualified_admin.user_id)
    await set_confidential(factory, qualified_user.user_id)
    await disable_account(factory, disabled_user.user_id)

    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as admin_http:
        ordinary = await create_kb(
            admin_http, f"batch-ordinary-{uuid4().hex}", "private", False
        )
        first_three = [users[index][0].user_id for index in range(3)]
        response = await batch_add(
            admin_http,
            ordinary["kb_id"],
            [*first_three, first_three[0], qualified_admin.user_id],
        )
        assert response.status_code == 200
        for user_id in first_three:
            assert await active_member_grant_count(
                factory, ordinary["kb_id"], user_id
            ) == 2
        assert await active_member_grant_count(
            factory, ordinary["kb_id"], qualified_admin.user_id
        ) == 2

        invalid_batch = await batch_add(
            admin_http,
            ordinary["kb_id"],
            [users[3][0].user_id, disabled_user.user_id],
            expected=409,
        )
        assert invalid_batch.status_code == 409
        assert await active_member_grant_count(
            factory, ordinary["kb_id"], users[3][0].user_id
        ) == 0

        role_invalid_batch = await batch_add(
            admin_http,
            ordinary["kb_id"],
            [users[3][0].user_id, super_id],
            expected=409,
        )
        assert role_invalid_batch.status_code == 409
        assert await active_member_grant_count(
            factory, ordinary["kb_id"], users[3][0].user_id
        ) == 0

        await invite(admin_http, ordinary["kb_id"], other_admin.user_id)

        # ADMIN cannot restore another ADMIN via the Undo endpoint.
        denied_admin_undo = await admin_http.post(
            f"{KNOWLEDGE}/{ordinary['kb_id']}/members/{other_admin.user_id}/undo",
            json={"rev": await kb_rev(admin_http, ordinary["kb_id"])},
        )
        assert denied_admin_undo.status_code == 403

    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as admin_http:
        # ADMIN can remove and really restore a USER through the same Grant path.
        await invite(
            admin_http, ordinary["kb_id"], first_three[0], actions=()
        )
        assert await active_member_grant_count(
            factory, ordinary["kb_id"], first_three[0]
        ) == 0
        restored = await admin_http.post(
            f"{KNOWLEDGE}/{ordinary['kb_id']}/members/{first_three[0]}/undo",
            json={"rev": await kb_rev(admin_http, ordinary["kb_id"])},
        )
        assert restored.status_code == 200, restored.text
        assert await active_member_grant_count(
            factory, ordinary["kb_id"], first_three[0]
        ) == 2

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        await invite(
            super_http, ordinary["kb_id"], other_admin.user_id, actions=()
        )
        restored_admin = await super_http.post(
            f"{KNOWLEDGE}/{ordinary['kb_id']}/members/{other_admin.user_id}/undo",
            json={"rev": await kb_rev(super_http, ordinary["kb_id"])},
        )
        assert restored_admin.status_code == 200, restored_admin.text
        assert await active_member_grant_count(
            factory, ordinary["kb_id"], other_admin.user_id
        ) == 2

    # Disabling a target after removal makes Undo fail without restoring Grants.
    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as admin_http:
        await invite(admin_http, ordinary["kb_id"], users[4][0].user_id)
        await invite(
            admin_http, ordinary["kb_id"], users[4][0].user_id, actions=()
        )
    await disable_account(factory, users[4][0].user_id)
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        disabled_undo = await super_http.post(
            f"{KNOWLEDGE}/{ordinary['kb_id']}/members/{users[4][0].user_id}/undo",
            json={"rev": await kb_rev(super_http, ordinary["kb_id"])},
        )
        assert disabled_undo.status_code == 409
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], users[4][0].user_id
    ) == 0

    # Confidential batch validation is all-or-nothing, and qualification loss
    # rejects a later real Undo while leaving the old Grant revoked.
    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as admin_http:
        confidential = await create_kb(
            admin_http, f"batch-conf-{uuid4().hex}", "private", True
        )
        denied_batch = await batch_add(
            admin_http,
            confidential["kb_id"],
            [qualified_user.user_id, first_three[2]],
            expected=403,
        )
        assert denied_batch.status_code == 403
        assert await active_member_grant_count(
            factory, confidential["kb_id"], qualified_user.user_id
        ) == 0
        await batch_add(
            admin_http,
            confidential["kb_id"],
            [qualified_user.user_id, qualified_user.user_id],
        )
        assert await active_member_grant_count(
            factory, confidential["kb_id"], qualified_user.user_id
        ) == 2
        await invite(
            admin_http,
            confidential["kb_id"],
            qualified_user.user_id,
            actions=(),
        )

    super_context = await context_for(factory, super_id)
    async with factory() as db:
        await user_admin.set_confidential_permission(
            db,
            super_context,
            qualified_user.user_id,
            granted=False,
            expected=True,
        )
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        unqualified_undo = await super_http.post(
            f"{KNOWLEDGE}/{confidential['kb_id']}/members/{qualified_user.user_id}/undo",
            json={"rev": await kb_rev(super_http, confidential["kb_id"])},
        )
        assert unqualified_undo.status_code == 403
    assert await active_member_grant_count(
        factory, confidential["kb_id"], qualified_user.user_id
    ) == 0

    # A concurrent invite and upgrade may serialize in either order. Once the
    # conversion succeeds, no unqualified effective membership may survive.
    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as first_http, kb_signed_in(
        factory, store, super_employee, super_secret
    ) as second_http:
        race_kb = await create_kb(
            first_http, f"concurrent-convert-{uuid4().hex}", "private", False
        )
        rev = await kb_rev(first_http, race_kb["kb_id"])
        batch_task = first_http.post(
            f"{KNOWLEDGE}/{race_kb['kb_id']}/members/batch",
            json={"rev": rev, "user_ids": [str(first_three[2])]},
        )
        convert_task = second_http.patch(
            f"{KNOWLEDGE}/{race_kb['kb_id']}",
            json={"rev": rev, "confidentiality": True},
        )
        batch_response, convert_response = await asyncio.gather(
            batch_task, convert_task
        )
        assert batch_response.status_code in {200, 403, 409}
        assert convert_response.status_code in {200, 409}
        if convert_response.status_code == 409:
            retry = await second_http.patch(
                f"{KNOWLEDGE}/{race_kb['kb_id']}",
                json={
                    "rev": await kb_rev(second_http, race_kb["kb_id"]),
                    "confidentiality": True,
                },
            )
            assert retry.status_code == 200, retry.text
        assert await active_member_grant_count(
            factory, race_kb["kb_id"], first_three[2]
        ) == 0

    # Undo revalidates the operator's current KB management permission.
    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as admin_http:
        await invite(admin_http, ordinary["kb_id"], users[3][0].user_id)
        await invite(
            admin_http, ordinary["kb_id"], users[3][0].user_id, actions=()
        )
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        await invite(
            super_http,
            ordinary["kb_id"],
            qualified_admin.user_id,
            actions=(),
        )
    async with kb_signed_in(
        factory, store, qualified_admin.employee_id, qualified_admin_secret
    ) as revoked_admin_http:
        revoked_operator_undo = await revoked_admin_http.post(
            f"{KNOWLEDGE}/{ordinary['kb_id']}/members/{users[3][0].user_id}/undo",
            json={"rev": 0},
        )
        assert revoked_operator_undo.status_code == 404
    assert await active_member_grant_count(
        factory, ordinary["kb_id"], users[3][0].user_id
    ) == 0


@integration
async def test_kb_delete_undo_restores_lifecycle_memberships_and_documents(factory, store):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    admin, admin_secret = await create_account(
        factory, super_id, "p2life-admin", role="ADMIN"
    )
    member, member_secret = await create_account(
        factory, super_id, "p2life-member"
    )
    outsider, outsider_secret = await create_account(
        factory, super_id, "p2life-outsider"
    )
    await set_confidential(factory, admin.user_id)

    async with kb_signed_in(
        factory, store, admin.employee_id, admin_secret
    ) as admin_http:
        created = await create_kb(
            admin_http, f"lifecycle-delete-{uuid4().hex}", "private", False
        )
        kb_id = created["kb_id"]
        configured = await admin_http.patch(
            f"{KNOWLEDGE}/{kb_id}",
            json={
                "rev": await kb_rev(admin_http, kb_id),
                "settings": {"display": "compact"},
            },
        )
        assert configured.status_code == 200, configured.text
        await invite(admin_http, kb_id, member.user_id)

    document_id, source_id = await seed_document(
        factory,
        super_id,
        kb_id,
        name=f"lifecycle-preserve-{uuid4().hex}.pdf",
    )

    async with kb_signed_in(
        factory, store, admin.employee_id, admin_secret
    ) as admin_http:
        deleted = await admin_http.request(
            "DELETE",
            f"{KNOWLEDGE}/{kb_id}",
            json={"rev": await kb_rev(admin_http, kb_id)},
        )
        assert deleted.status_code == 200, deleted.text
        deleted_body = deleted.json()
        deletion_id = deleted_body["deletion_id"]
        assert deletion_id
        assert deleted_body["undo_expires_at"]
        assert deleted_body["state"] == "gone"
        assert deleted_body["settings"] == {"display": "compact"}
        assert "_cdp_delete_undo" not in deleted_body["settings"]

    async with factory() as db:
        internal_settings = await db.scalar(text("""
            SELECT settings->'_cdp_delete_undo' FROM v5_knowledge_bases
             WHERE kb_id=:kb
        """), {"kb": kb_id})
        assert internal_settings["deletion_id"] == deletion_id
        assert internal_settings["previous_state"] == "active"
        assert internal_settings["active_document_ids"] == [str(document_id)]
        link_state = await db.scalar(text("""
            SELECT state FROM v5_document_kb_links
             WHERE kb_id=:kb AND document_id=:document
        """), {"kb": kb_id, "document": document_id})
        assert link_state == "removing"
    assert await active_member_grant_count(factory, kb_id, admin.user_id) == 2
    assert await active_member_grant_count(factory, kb_id, member.user_id) == 2
    assert await preserved(factory, document_id, source_id) == (1, 1, 1)

    async with kb_signed_in(
        factory, store, outsider.employee_id, outsider_secret
    ) as outsider_http:
        denied = await outsider_http.post(
            f"{KNOWLEDGE}/{kb_id}/deletions/{deletion_id}/undo"
        )
        assert denied.status_code == 404

    async with kb_signed_in(
        factory, store, admin.employee_id, admin_secret
    ) as admin_http:
        wrong_operation = await admin_http.post(
            f"{KNOWLEDGE}/{kb_id}/deletions/{uuid4()}/undo"
        )
        assert wrong_operation.status_code == 409
        undo_one, undo_two = await asyncio.gather(
            admin_http.post(
                f"{KNOWLEDGE}/{kb_id}/deletions/{deletion_id}/undo"
            ),
            admin_http.post(
                f"{KNOWLEDGE}/{kb_id}/deletions/{deletion_id}/undo"
            ),
        )
        assert sorted([undo_one.status_code, undo_two.status_code]) == [200, 404]
        restored = undo_one if undo_one.status_code == 200 else undo_two
        assert restored.status_code == 200, restored.text
        restored_body = restored.json()
        assert restored_body["state"] == "active"
        assert restored_body["settings"] == {"display": "compact"}

    assert await active_member_grant_count(factory, kb_id, admin.user_id) == 2
    assert await active_member_grant_count(factory, kb_id, member.user_id) == 2
    assert await preserved(factory, document_id, source_id) == (1, 1, 1)
    async with factory() as db:
        link_state = await db.scalar(text("""
            SELECT state FROM v5_document_kb_links
             WHERE kb_id=:kb AND document_id=:document
        """), {"kb": kb_id, "document": document_id})
        same_document_count = await db.scalar(text("""
            SELECT count(*) FROM v5_documents
             WHERE document_id=:document
        """), {"document": document_id})
    assert link_state == "active"
    assert same_document_count == 1

    async with kb_signed_in(
        factory, store, member.employee_id, member_secret
    ) as member_http:
        assert (await member_http.get(f"{KNOWLEDGE}/{kb_id}")).status_code == 200

    # A persisted deletion expires by server time and cannot be restored later.
    async with kb_signed_in(
        factory, store, admin.employee_id, admin_secret
    ) as admin_http:
        second_delete = await admin_http.request(
            "DELETE",
            f"{KNOWLEDGE}/{kb_id}",
            json={"rev": await kb_rev(admin_http, kb_id)},
        )
        assert second_delete.status_code == 200
        second_id = second_delete.json()["deletion_id"]
    async with factory.begin() as db:
        await db.execute(text("""
            UPDATE v5_knowledge_bases
               SET settings=jsonb_set(
                   settings,
                   '{_cdp_delete_undo,expires_at}',
                   to_jsonb((clock_timestamp()-interval '1 second')::text)
               )
             WHERE kb_id=:kb
        """), {"kb": kb_id})
    async with kb_signed_in(
        factory, store, admin.employee_id, admin_secret
    ) as admin_http:
        expired = await admin_http.post(
            f"{KNOWLEDGE}/{kb_id}/deletions/{second_id}/undo"
        )
        assert expired.status_code == 409
    async with factory() as db:
        state = await db.scalar(text("""
            SELECT state FROM v5_knowledge_bases WHERE kb_id=:kb
        """), {"kb": kb_id})
    assert state == "gone"

    # Public deletion uses the same operation ID and SA-only restore boundary.
    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        public = await create_kb(
            super_http, f"lifecycle-public-{uuid4().hex}", "public", False
        )
        archived_public = await super_http.patch(
            f"{KNOWLEDGE}/{public['kb_id']}",
            json={"rev": await kb_rev(super_http, public["kb_id"]), "state": "archived"},
        )
        assert archived_public.status_code == 200
        public_deleted = await super_http.request(
            "DELETE",
            f"{KNOWLEDGE}/{public['kb_id']}",
            json={"rev": await kb_rev(super_http, public["kb_id"])},
        )
        assert public_deleted.status_code == 200
        public_undo = await super_http.post(
            f"{KNOWLEDGE}/{public['kb_id']}/deletions/{public_deleted.json()['deletion_id']}/undo"
        )
        assert public_undo.status_code == 200
        assert public_undo.json()["visibility"] == "public"
        assert public_undo.json()["state"] == "archived"


@integration
async def test_kb_list_filters_are_bounded_by_current_account_permissions(factory, store):
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    plain_user, plain_user_secret = await create_account(
        factory, super_id, "p2filter-plain-user"
    )
    confidential_user, confidential_user_secret = await create_account(
        factory, super_id, "p2filter-conf-user"
    )
    plain_admin, plain_admin_secret = await create_account(
        factory, super_id, "p2filter-plain-admin", role="ADMIN"
    )
    await set_confidential(factory, confidential_user.user_id)

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        public_ordinary = await create_kb(
            super_http, f"filter-public-o-{uuid4().hex}", "public", False
        )
        public_confidential = await create_kb(
            super_http, f"filter-public-c-{uuid4().hex}", "public", True
        )
        archived = await create_kb(
            super_http, f"filter-archived-{uuid4().hex}", "public", False
        )
        archived_response = await super_http.patch(
            f"{KNOWLEDGE}/{archived['kb_id']}",
            json={"rev": await kb_rev(super_http, archived["kb_id"]), "state": "archived"},
        )
        assert archived_response.status_code == 200

    async with kb_signed_in(
        factory, store, plain_user.employee_id, plain_user_secret
    ) as user_http:
        assert (await user_http.get(
            KNOWLEDGE, params={"confidentiality": "true"}
        )).status_code == 403
        assert (await user_http.get(
            KNOWLEDGE, params={"lifecycle_status": "archived"}
        )).status_code == 403
        unrestricted = await list_page(user_http)
        returned_ids = {item["kb_id"] for item in unrestricted["items"]}
        assert public_ordinary["kb_id"] in returned_ids
        assert public_confidential["kb_id"] not in returned_ids
        assert archived["kb_id"] not in returned_ids
        assert all(
            item["visibility"] == "public" or item["confidential"] is False
            for item in unrestricted["items"]
        )
        assert all(item["state"] == "active" for item in unrestricted["items"])
        ordinary_filter = await user_http.get(
            KNOWLEDGE, params={"confidentiality": "false", "lifecycle_status": "active"}
        )
        assert ordinary_filter.status_code == 200

    async with kb_signed_in(
        factory, store, plain_admin.employee_id, plain_admin_secret
    ) as admin_http:
        assert (await admin_http.get(
            KNOWLEDGE, params={"confidentiality": "true"}
        )).status_code == 403
        admin_list = await list_page(admin_http)
        assert all(item["confidential"] is False for item in admin_list["items"])
        assert public_ordinary["kb_id"] in {
            item["kb_id"] for item in admin_list["items"]
        }

    async with kb_signed_in(
        factory, store, confidential_user.employee_id, confidential_user_secret
    ) as confidential_http:
        visible = await list_page(confidential_http, public_confidential["name"])
        assert visible["total"] == 1
        assert (await confidential_http.get(
            KNOWLEDGE, params={"confidentiality": "true"}
        )).status_code == 200
        assert (await confidential_http.get(
            KNOWLEDGE, params={"lifecycle_status": "archived"}
        )).status_code == 403

    async with kb_signed_in(
        factory, store, super_employee, super_secret
    ) as super_http:
        full = await super_http.get(
            KNOWLEDGE,
            params={"confidentiality": "true", "lifecycle_status": "archived"},
        )
        assert full.status_code == 200
        assert (await list_page(
            super_http, public_confidential["name"]
        ))["total"] == 1

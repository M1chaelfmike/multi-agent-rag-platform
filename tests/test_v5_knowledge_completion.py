"""Knowledge-base completion contracts against the isolated PostgreSQL 17 database."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import secrets
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import SecretStr, ValidationError
import pytest
from sqlalchemy import text
from starlette.requests import Request

from app.api import knowledge as knowledge_api
from app.api import private_assets as private_assets_api
from app.schemas.knowledge import CreateKB, EditKB, Library
from app.services import authentication
from tests.test_v5_assets import ROOT as ASSET_ROOT
from tests.test_v5_assets import accepted, pdf, store, upload
from tests.test_v5_identity import HEADERS, LOGIN, call, client, integration
from tests.test_v5_knowledge import kb_manager, ROOT, actor, attach, document, member
from tests.test_v5_user_admin import create_account, ensure_super_admin


def request_with_query(query):
    return Request({
        "type": "http",
        "method": "GET",
        "path": "/",
        "query_string": query.encode(),
        "headers": [],
    })


def test_knowledge_completion_schema_and_query_contract():
    created = CreateKB(name="Research", description="notes", confidentiality=False)
    assert created.name == "Research" and created.slug is None
    assert created.visibility == "private" and created.confidentiality is False
    legacy = CreateKB(slug="Legacy")
    assert legacy.name == "Legacy"
    with pytest.raises(ValidationError):
        CreateKB()
    with pytest.raises(ValidationError):
        CreateKB(name="One", slug="Two")
    with pytest.raises(ValidationError):
        EditKB(rev=0)

    library = Library(
        kb_id=uuid4(),
        owner_id=uuid4(),
        name="Library",
        slug="Library",
        description=None,
        visibility="public",
        confidential=False,
        settings={},
        state="archived",
        config_rev=0,
        rev=1,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    assert library.lifecycle_status == "archived"
    assert library.confidentiality is False

    filters = knowledge_api.library_query(request_with_query(
        "limit=10&offset=20&q=research&lifecycle_status=active"
        "&visibility=public&confidentiality=false"
    ))
    assert filters == {
        "limit": 10,
        "offset": 20,
        "counted": True,
        "q": "research",
        "state": "active",
        "visibility": "public",
        "confidential": False,
    }
    with pytest.raises(HTTPException) as error:
        knowledge_api.library_query(request_with_query("confidentiality=maybe"))
    assert error.value.status_code == 400
    with pytest.raises(HTTPException):
        knowledge_api.library_query(request_with_query("unknown=value"))
    deleted_filter = knowledge_api.library_query(request_with_query(
        "limit=20&owner_status=deleted"
    ))
    assert deleted_filter["owner_status"] == "deleted"
    with pytest.raises(HTTPException):
        knowledge_api.library_query(request_with_query("owner_status=normal"))
    with pytest.raises(HTTPException):
        knowledge_api.library_query(request_with_query(
            "owner_id=00000000-0000-0000-0000-000000000001&owner_status=deleted"
        ))
    documents = knowledge_api.document_query(request_with_query("q=report&file_type=PDF&limit=5"))
    assert documents == {"limit": 5, "offset": 0, "counted": True, "q": "report", "file_type": "pdf"}
    assert knowledge_api.owner_options_query(request_with_query("q=owner")) == {"q": "owner"}
    with pytest.raises(HTTPException):
        knowledge_api.owner_options_query(request_with_query("q=a&q=b"))


@asynccontextmanager
async def signed_actor(factory, store, employee_id, password):
    async with client(factory) as http:
        app = http._transport.app
        app.include_router(knowledge_api.router, prefix="/api/v1")
        app.include_router(private_assets_api.router, prefix="/api/v1")
        app.dependency_overrides[private_assets_api.storage] = lambda: store
        http.headers.update(HEADERS)
        response = await http.post(LOGIN, json={
            "employee_id": employee_id,
            "password": password.get_secret_value(),
        })
        assert response.status_code == 204, response.text
        yield http


@integration
async def test_knowledge_metadata_search_filters_lifecycle_and_logical_delete(factory, store):
    async with kb_manager(factory, store) as (owner, uid, _), actor(factory, store) as (other, other_id, _):
        assert (await owner.post(ROOT, json={
            "name": "Restricted Public KB", "visibility": "public", "confidentiality": False,
        })).status_code == 403
        assert (await other.post(ROOT, json={
            "name": "Restricted Private KB", "visibility": "private", "confidentiality": False,
        })).status_code == 403
        created = await owner.post(ROOT, json={
            "name": "Alpha KB",
            "description": "Machine learning notes",
            "visibility": "private",
            "confidentiality": False,
            "settings": {"language": "en"},
        })
        assert created.status_code == 201, created.text
        first = created.json()
        kb_id = first["kb_id"]
        path = ROOT + "/" + kb_id
        assert first["name"] == first["slug"] == "Alpha KB"
        assert first["owner_id"] == str(uid)
        assert first["description"] == "Machine learning notes"
        assert first["visibility"] == "private"
        assert first["confidential"] is False and first["confidentiality"] is False
        assert first["state"] == first["lifecycle_status"] == "active"
        assert datetime.fromisoformat(first["created_at"]) <= datetime.fromisoformat(first["updated_at"])

        legacy = await owner.post(ROOT, json={"slug": "Legacy KB"})
        assert legacy.status_code == 201
        assert legacy.json()["name"] == "Legacy KB"
        assert legacy.json()["visibility"] == "private"
        assert legacy.json()["confidential"] is True

        assert (await other.get(ROOT)).json() == []
        assert (await other.get(path)).status_code == 404
        await member(owner, path, other_id, 0, ["view"])
        visible = await other.get(ROOT, params={"limit": 50})
        assert visible.status_code == 200
        assert [item["kb_id"] for item in visible.json()["items"]] == [kb_id]

        name_search = await owner.get(ROOT, params={"limit": 20, "q": "alpha"})
        description_search = await owner.get(ROOT, params={"limit": 20, "q": "learning"})
        assert [item["kb_id"] for item in name_search.json()["items"]] == [kb_id]
        assert [item["kb_id"] for item in description_search.json()["items"]] == [kb_id]
        filtered = await owner.get(ROOT, params={
            "limit": 20,
            "q": "learning",
            "owner_id": str(uid),
            "lifecycle_status": "active",
            "visibility": "private",
            "confidentiality": "false",
        })
        assert [item["kb_id"] for item in filtered.json()["items"]] == [kb_id]

        current = (await owner.get(path)).json()
        edited = await owner.patch(path, json={
            "rev": current["rev"],
            "name": "Renamed KB",
            "description": "Updated description",
            "visibility": "private",
            "confidentiality": True,
        })
        assert edited.status_code == 200, edited.text
        edited_body = edited.json()
        assert edited_body["name"] == edited_body["slug"] == "Renamed KB"
        assert edited_body["description"] == "Updated description"
        assert edited_body["visibility"] == "private"
        assert edited_body["confidential"] is True and edited_body["confidentiality"] is True
        assert edited_body["settings"] == {"language": "en"}
        assert datetime.fromisoformat(edited_body["updated_at"]) >= datetime.fromisoformat(first["created_at"])

        cleared = await owner.patch(path, json={
            "rev": edited_body["rev"],
            "description": None,
        })
        assert cleared.status_code == 200
        assert cleared.json()["description"] is None
        assert (await owner.patch(path, json={
            "rev": current["rev"],
            "description": "stale",
        })).status_code == 409

        archived = await owner.patch(path, json={
            "rev": cleared.json()["rev"],
            "state": "archived",
        })
        assert archived.status_code == 200
        assert archived.json()["lifecycle_status"] == "archived"
        assert (await other.get(path)).status_code == 404
        archived_list = await owner.get(ROOT, params={"limit": 20, "lifecycle_status": "archived"})
        assert [item["kb_id"] for item in archived_list.json()["items"]] == [kb_id]
        active = await owner.patch(path, json={
            "rev": archived.json()["rev"],
            "state": "active",
        })
        assert active.status_code == 200

        asset = accepted(await upload(owner, pdf(), key="delete-kb-asset", name="delete-kb.pdf"))
        doc_id = document(await attach(
            owner, path, asset, key="delete-kb-attach", name="delete-kb.pdf"
        ))
        deleted = await owner.request("DELETE", path, json={"rev": active.json()["rev"]})
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["state"] == deleted.json()["lifecycle_status"] == "gone"
        assert (await owner.get(path)).status_code == 404
        assert (await owner.get(path + "/documents/" + doc_id)).status_code == 404
        assert (await owner.get(ASSET_ROOT + "/" + asset)).status_code == 200
        remaining = await owner.get(ROOT, params={"limit": 50})
        assert kb_id not in {item["kb_id"] for item in remaining.json()["items"]}
        assert (await owner.request("DELETE", path, json={"rev": deleted.json()["rev"]})).status_code == 404

        async with factory() as db:
            preserved = (await db.execute(text("""
                SELECT k.state,
                       (SELECT count(*) FROM kb_documents WHERE kb_id=:kb AND kb_document_id=:doc),
                       (SELECT count(*) FROM assets WHERE asset_id=:asset AND state='active'),
                       (SELECT count(*) FROM contents c JOIN assets a USING(content_id)
                        WHERE a.asset_id=:asset AND c.state='verified')
                FROM v5_knowledge_bases k WHERE k.kb_id=:kb
            """), {"kb": UUID(kb_id), "doc": UUID(doc_id), "asset": UUID(asset)})).one()
            assert tuple(preserved) == ("gone", 1, 1, 1)


@integration
async def test_document_metadata_asset_exclusion_admission_idempotency_and_removal(factory, store):
    async with kb_manager(factory, store) as (owner, _, _), actor(factory, store) as (other, other_id, _):
        first_kb = (await owner.post(ROOT, json={
            "name": "Documents A", "confidentiality": False,
        })).json()
        second_kb = (await owner.post(ROOT, json={
            "name": "Documents B", "confidentiality": False,
        })).json()
        kb = ROOT + "/" + first_kb["kb_id"]
        other_kb = ROOT + "/" + second_kb["kb_id"]
        data1, data2, data3 = pdf(), pdf(), pdf()
        asset1 = accepted(await upload(owner, data1, key="doc-asset-1", name="alpha-report.pdf"))
        asset2 = accepted(await upload(owner, data2, key="doc-asset-2", name="beta-paper.pdf"))
        asset3 = accepted(await upload(owner, data3, key="doc-asset-3", name="gamma-notes.pdf"))

        first = await attach(owner, kb, asset1, key="doc-first", name="alpha-report.pdf")
        doc1 = document(first)
        second = await attach(owner, kb, asset2, key="doc-second", name="beta-paper.pdf")
        doc2 = document(second)

        listed = await owner.get(kb + "/documents", params={"limit": 20})
        assert listed.status_code == 200
        items = listed.json()["items"]
        assert {item["kb_document_id"] for item in items} == {doc1, doc2}
        by_id = {item["kb_document_id"]: item for item in items}
        assert by_id[doc1]["file_type"] == "pdf" and by_id[doc1]["size_bytes"] == len(data1)
        assert by_id[doc2]["file_type"] == "pdf" and by_id[doc2]["size_bytes"] == len(data2)
        assert by_id[doc1]["asset_id"] == asset1
        assert by_id[doc2]["asset_id"] == asset2
        assert all("processing_status" not in item and "run_status" not in item for item in items)

        searched = await owner.get(kb + "/documents", params={"limit": 20, "q": "alpha"})
        assert [item["kb_document_id"] for item in searched.json()["items"]] == [doc1]
        typed = await owner.get(kb + "/documents", params={"limit": 20, "file_type": "pdf"})
        assert {item["kb_document_id"] for item in typed.json()["items"]} == {doc1, doc2}
        other_type = await owner.get(kb + "/documents", params={"limit": 20, "file_type": "txt"})
        assert other_type.json()["items"] == []

        available = await owner.get(ASSET_ROOT, params={"kb_id": kb.rsplit("/", 1)[-1], "limit": 20})
        assert available.status_code == 200, available.text
        available_items = available.json()["items"]
        assert [item["asset_id"] for item in available_items] == [asset3]
        assert available_items[0]["file_type"] == "pdf"
        assert available_items[0]["size_bytes"] == len(data3)
        searched_assets = await owner.get(ASSET_ROOT, params={
            "kb_id": kb.rsplit("/", 1)[-1], "q": "gamma", "limit": 20,
        })
        assert [item["asset_id"] for item in searched_assets.json()["items"]] == [asset3]
        assert (await other.get(ASSET_ROOT, params={
            "kb_id": kb.rsplit("/", 1)[-1], "limit": 20,
        })).status_code == 404
        await member(owner, kb, other_id, 0, ["view"])
        assert (await other.get(ASSET_ROOT, params={
            "kb_id": kb.rsplit("/", 1)[-1], "limit": 20,
        })).status_code == 403

        replay = await attach(owner, kb, asset1, key="doc-first", name="alpha-report.pdf")
        assert document(replay) == doc1
        reused = await attach(owner, kb, asset1, key="doc-reuse", name="alpha-report.pdf")
        assert document(reused) == doc1
        other_doc = document(await attach(
            owner, other_kb, asset1, key="other-doc", name="alpha-report.pdf"
        ))
        assert other_doc != doc1
        other_view = await owner.get(other_kb + "/documents/" + other_doc)
        assert other_view.status_code == 200
        assert other_view.json()["asset_id"] == asset1

        async with factory() as db:
            runs = await db.scalar(text("""
                SELECT (SELECT count(*) FROM v5_runs WHERE doc_id=:one)
                     + (SELECT count(*) FROM v5_runs WHERE doc_id=:two)
            """), {"one": UUID(doc1), "two": UUID(other_doc)})
            assert runs == 0

        doc_path = kb + "/documents/" + doc1
        assert (await owner.request("DELETE", doc_path, json={"rev": 99})).status_code == 409
        removed = await owner.request("DELETE", doc_path, json={"rev": 0})
        assert removed.status_code == 200, removed.text
        assert removed.json()["state"] == "retired"
        assert removed.json()["file_type"] == "pdf"
        replayed = await owner.request("DELETE", doc_path, json={"rev": removed.json()["rev"]})
        assert replayed.status_code == 200
        assert replayed.json()["state"] == "retired"
        assert (await owner.request("DELETE", doc_path, json={"rev": 0})).status_code == 409
        assert (await owner.get(other_kb + "/documents/" + other_doc)).status_code == 200
        assert (await owner.get(ASSET_ROOT + "/" + asset1)).status_code == 200

        async with factory() as db:
            states = (await db.execute(text("""
                SELECT kb_document_id,state FROM kb_documents
                WHERE kb_document_id IN (:one,:two)
            """), {"one": UUID(doc1), "two": UUID(other_doc)})).all()
            assert dict(states) == {UUID(doc1): "retired", UUID(other_doc): "active"}



@integration
async def test_private_kb_member_management_and_document_inheritance(factory, store):
    async with (
        kb_manager(factory, store) as (owner, owner_id, _),
        actor(factory, store) as (member_http, member_id, member_name),
        actor(factory, store) as (_, other_id, other_name),
        actor(factory, store) as (_, disabled_id, disabled_name),
    ):
        suffix = uuid4().hex[:10]
        created = await owner.post(ROOT, json={
            "name": "Private Members " + suffix,
            "visibility": "private",
            "confidentiality": False,
        })
        assert created.status_code == 201, created.text
        kb = ROOT + "/" + created.json()["kb_id"]

        initial = (await owner.get(kb + "/members")).json()
        assert sorted(row["role"] for row in initial) == ["ADMIN", "SUPER_ADMIN"]
        assert {row["grantee_id"] for row in initial if not row["system_managed"]} == {owner_id}
        assert (await member_http.get(kb + "/members")).status_code == 404
        assert (await owner.put(
            f"{kb}/members/{owner_id}", json={"rev": 0, "actions": []},
        )).status_code == 403

        added = await owner.put(
            f"{kb}/members/{member_id}", json={"rev": 0, "actions": ["view"]},
        )
        assert added.status_code == 200 and added.json()["rev"] == 1
        duplicate = await owner.put(
            f"{kb}/members/{member_id}", json={"rev": 1, "actions": ["view"]},
        )
        assert duplicate.status_code == 409
        assert (await owner.get(kb)).json()["rev"] == 1
        listed = await owner.get(kb + "/members")
        assert listed.status_code == 200
        assert [row for row in listed.json() if row["grantee_id"] != member_id] == initial
        assert [row for row in listed.json() if row["grantee_id"] == member_id] == [{
            "grantee_id": member_id,
            "employee_id": member_name,
            "name": member_name,
            "status": "ACTIVE",
            "actions": ["view", "add"],
            "role": "USER",
            "system_managed": False,
        }]

        search_member = await owner.get(
            kb + "/member-options", params={"q": member_name},
        )
        assert search_member.json() == {"items": []}
        search_other = await owner.get(
            kb + "/member-options", params={"q": other_name},
        )
        assert search_other.json() == {"items": [{
            "user_id": other_id,
            "employee_id": other_name,
            "name": other_name,
            "role": "USER",
        }]}
        assert (await member_http.put(
            f"{kb}/members/{other_id}", json={"rev": 1, "actions": ["view"]},
        )).status_code == 403

        await call(factory, authentication.manage, "disable", disabled_name)
        assert (await owner.put(
            f"{kb}/members/{disabled_id}", json={"rev": 1, "actions": ["view"]},
        )).status_code == 409
        assert (await owner.get(
            kb + "/member-options", params={"q": disabled_name},
        )).json() == {"items": []}

        first_asset = accepted(await upload(
            owner, pdf(), key="member-first-asset-" + suffix, name="first.pdf",
        ))
        first_doc = document(await attach(
            owner, kb, first_asset, key="member-first-doc-" + suffix, name="first.pdf", confidential=False,
        ))
        listed_docs = await member_http.get(kb + "/documents", params={"limit": 20})
        assert [item["kb_document_id"] for item in listed_docs.json()["items"]] == [first_doc]
        assert (await member_http.get(kb + "/documents/" + first_doc)).status_code == 200

        second_asset = accepted(await upload(
            owner, pdf(), key="member-second-asset-" + suffix, name="second.pdf",
        ))
        second_doc = document(await attach(
            owner, kb, second_asset, key="member-second-doc-" + suffix, name="second.pdf", confidential=False,
        ))
        assert {item["kb_document_id"] for item in (
            await member_http.get(kb + "/documents", params={"limit": 20})
        ).json()["items"]} == {first_doc, second_doc}
        assert (await member_http.get(kb + "/documents/" + second_doc)).status_code == 200

        other_kb = ROOT + "/" + (await owner.post(ROOT, json={
            "name": "Other Private " + suffix,
            "visibility": "private",
            "confidentiality": False,
        })).json()["kb_id"]
        other_asset = accepted(await upload(
            owner, pdf(), key="member-other-asset-" + suffix, name="other.pdf",
        ))
        other_doc = document(await attach(
            owner, other_kb, other_asset, key="member-other-doc-" + suffix, name="other.pdf", confidential=False,
        ))
        assert (await member_http.get(other_kb + "/documents/" + other_doc)).status_code == 404
        other_added = await owner.put(
            f"{other_kb}/members/{member_id}", json={"rev": 0, "actions": ["view"]},
        )
        assert other_added.status_code == 200

        removed = await owner.put(
            f"{kb}/members/{member_id}", json={"rev": 1, "actions": []},
        )
        assert removed.status_code == 200 and removed.json()["rev"] == 2
        assert (await member_http.get(kb + "/documents/" + first_doc)).status_code == 404
        assert (await member_http.get(kb + "/documents/" + second_doc)).status_code == 404
        assert (await member_http.get(other_kb + "/documents/" + other_doc)).status_code == 200
        assert (await owner.get(kb + "/members")).json() == initial
        assert {row["grantee_id"] for row in (await owner.get(other_kb + "/members")).json()} == {
            member_id, *(row["grantee_id"] for row in initial),
        }

        restored = await owner.put(
            f"{kb}/members/{member_id}", json={"rev": 2, "actions": ["view"]},
        )
        assert restored.status_code == 200 and restored.json()["rev"] == 3
        assert (await member_http.get(kb + "/documents/" + first_doc)).status_code == 200
        assert (await member_http.get(kb + "/documents/" + second_doc)).status_code == 200
        assert (await member_http.get(other_kb + "/documents/" + other_doc)).status_code == 200

        from tests.test_v5_authorization import ledger
        events = await ledger(kb)
        actions = {event[1] for event in events}
        assert {"kb.membership", "policy.allow", "policy.revoke"} <= actions


@integration
async def test_knowledge_acl_roles_and_super_admin_boundaries(factory, store):
    super_id, super_employee, super_password = await ensure_super_admin(factory)
    admin, admin_password = await create_account(
        factory, super_id, "knowledge-admin", role="ADMIN"
    )
    async with kb_manager(factory, store) as (owner, _, _), actor(factory, store) as (other, other_id, _):
        other_asset = accepted(await upload(other, pdf(), key="other-acl", name="other.pdf"))
        created = await owner.post(ROOT, json={
            "name": "ACL Private Metadata",
            "visibility": "private",
            "confidentiality": False,
        })
        assert created.status_code == 201
        kb_id = created.json()["kb_id"]
        kb = ROOT + "/" + kb_id
        asset = accepted(await upload(owner, pdf(), key="owner-acl", name="owner.pdf"))
        doc_id = document(await attach(owner, kb, asset, key="owner-attach", name="owner.pdf", confidential=False))

        # A non-confidential private KB still requires explicit resource grants.
        assert kb_id not in {
            item["kb_id"] for item in (await other.get(ROOT, params={"limit": 50})).json()["items"]
        }
        assert (await other.get(kb)).status_code == 404
        assert (await other.post(
            kb + "/documents",
            headers={"Idempotency-Key": "other-hidden-attach"},
            json={"asset_id": other_asset, "name": "other.pdf"},
        )).status_code == 404

        async with signed_actor(factory, store, admin.employee_id, admin_password) as admin_http:
            assert kb_id not in {
                item["kb_id"]
                for item in (await admin_http.get(ROOT, params={"limit": 50})).json()["items"]
            }
            assert (await admin_http.get(kb)).status_code == 404
            assert (await admin_http.put(
                f"{kb}/members/{other_id}", json={"rev": 0, "actions": ["view"]},
            )).status_code == 404
            await member(owner, kb, admin.user_id, 0, ["view"])
            assert (await admin_http.get(kb)).status_code == 200
            visible_docs = await admin_http.get(kb + "/documents", params={"limit": 20})
            assert visible_docs.status_code == 200
            visible_items = visible_docs.json()["items"]
            assert len(visible_items) == 1
            assert visible_items[0]["kb_document_id"] == doc_id
            assert visible_items[0]["asset_id"] == asset
            # Explicit asset deny must win over the same document's inherited read.
            deny_asset = await owner.put(
                ROOT + "/grants/asset_id/" + asset + "/" + str(admin.user_id),
                json={"rev": 0, "action": "view", "effect": "deny"},
            )
            assert deny_asset.status_code == 200, deny_asset.text
            visible_items = (await admin_http.get(kb + "/documents", params={"limit": 20})).json()["items"]
            assert len(visible_items) == 1 and visible_items[0]["kb_document_id"] == doc_id
            assert visible_items[0]["asset_id"] is None
            assert (await admin_http.get(f"{kb}/documents/{doc_id}")).json()["asset_id"] is None
            manage_attempt = await admin_http.put(
                f"{kb}/members/{other_id}", json={"rev": 1, "actions": ["view"]},
            )
            assert manage_attempt.status_code == 200
            assert (await admin_http.put(
                f"{kb}/members/{other_id}", json={"rev": 2, "actions": []},
            )).status_code == 200
            assert (await admin_http.put(
                f"{kb}/members/{super_id}", json={"rev": 3, "actions": []},
            )).status_code == 403
            current_doc = await owner.get(kb + "/documents/" + doc_id)
            assert current_doc.status_code == 200
            granted = await owner.put(
                ROOT + "/grants/doc_id/" + doc_id + "/" + str(admin.user_id),
                json={
                    "rev": current_doc.json()["rev"],
                    "action": "view",
                    "effect": "allow",
                },
            )
            assert granted.status_code == 200, granted.text
            granted_docs = await admin_http.get(kb + "/documents", params={"limit": 20})
            assert granted_docs.status_code == 200
            assert len(granted_docs.json()["items"]) == 1
            assert granted_docs.json()["items"][0]["asset_id"] is None
            assert (await admin_http.post(
                kb + "/documents",
                headers={"Idempotency-Key": "admin-no-add"},
                json={"asset_id": other_asset, "name": "other.pdf"},
            )).status_code == 404
            denied = await owner.put(
                ROOT + "/grants/doc_id/" + doc_id + "/" + str(admin.user_id),
                json={"rev": granted.json()["rev"], "action": "delete", "effect": "deny"},
            )
            assert denied.status_code == 200
            assert (await admin_http.request(
                "DELETE", kb + "/documents/" + doc_id, json={"rev": denied.json()["rev"]}
            )).status_code == 403

        async with signed_actor(factory, store, super_employee, super_password) as super_http:
            listed = await super_http.get(ROOT, params={"limit": 100})
            assert kb_id in {item["kb_id"] for item in listed.json()["items"]}
            current_kb = await super_http.get(kb)
            assert current_kb.status_code == 200
            super_added = await super_http.put(
                f"{kb}/members/{other_id}",
                json={"rev": current_kb.json()["rev"], "actions": ["view"]},
            )
            assert super_added.status_code == 200
            super_members = await super_http.get(kb + "/members")
            assert super_members.status_code == 200
            assert str(other_id) in {
                item["grantee_id"] for item in super_members.json()
            }
            super_removed = await super_http.put(
                f"{kb}/members/{other_id}",
                json={"rev": super_added.json()["rev"], "actions": []},
            )
            assert super_removed.status_code == 200
            super_docs = await super_http.get(kb + "/documents", params={"limit": 20})
            by_id = {item["kb_document_id"]: item for item in super_docs.json()["items"]}
            assert doc_id in by_id and by_id[doc_id]["asset_id"] == asset
            added = await attach(super_http, kb, other_asset, key="super-add", name="other.pdf")
            added_doc = document(added)
            removed = await super_http.request(
                "DELETE", kb + "/documents/" + added_doc, json={"rev": 0}
            )
            assert removed.status_code == 200, removed.text
            assert removed.json()["state"] == "retired"


@integration
async def test_owner_status_aggregation_preserves_identity_and_acl(factory, store):
    suffix = uuid4().hex[:12]
    owner_a, owner_b, owner_c, owner_d, owner_e, owner_unknown = (uuid4() for _ in range(6))
    subjects = {
        "a": f"owner-a-{suffix}",
        "b": f"owner-b-{suffix}",
        "c": f"owner-c-{suffix}",
        "d": f"owner-d-{suffix}",
        "e": f"owner-e-{suffix}",
        "unknown": f"owner-unknown-{suffix}",
    }
    secret = SecretStr(secrets.token_urlsafe(24))
    verifier = await authentication.password_verifier(secret)
    kb_ids = {name: uuid4() for name in (
        "a", "b", "c", "d_visible", "d_hidden", "e", "unknown"
    )}
    owners = {
        "a": owner_a,
        "b": owner_b,
        "c": owner_c,
        "d_visible": owner_d,
        "d_hidden": owner_d,
        "e": owner_e,
        "unknown": owner_unknown,
    }
    async with factory.begin() as db:
        for key, user_id, principal_status, account_status, name in (
            ("a", owner_a, "active", "ACTIVE", "正常用户 A"),
            ("b", owner_b, "active", "ACTIVE", "正常用户 B"),
            ("c", owner_c, "disabled", "DELETED", "已删除用户 C"),
            ("d", owner_d, "disabled", "DELETED", "已删除用户 D"),
            ("e", owner_e, "disabled", "DELETED", "已删除用户 E"),
            ("unknown", owner_unknown, "active", None, None),
        ):
            await db.execute(text("""
                INSERT INTO principals(principal_id,issuer,subject,kind,status,auth_epoch)
                VALUES(:user_id,'local',:subject,'user',:status,0)
            """), {
                "user_id": user_id,
                "subject": subjects[key],
                "status": principal_status,
            })
            if account_status is not None:
                await db.execute(text("""
                    INSERT INTO user_accounts(user_id,name,role,status)
                    VALUES(:user_id,:name,'USER',:status)
                """), {"user_id": user_id, "name": name, "status": account_status})
        await db.execute(text(
            "INSERT INTO local_credentials(user_id,password_hash) VALUES(:user_id,:verifier)"
        ), {"user_id": owner_a, "verifier": verifier})
        for key, kb_id in kb_ids.items():
            await db.execute(text("""
                INSERT INTO v5_knowledge_bases(
                    kb_id,owner_id,name,slug,state,settings,visibility,confidential
                ) VALUES(:kb_id,:owner_id,:name,:slug,'active','{}'::jsonb,'private',false)
            """), {
                "kb_id": kb_id,
                "owner_id": owners[key],
                "name": f"Owner filter {key} {suffix}",
                "slug": f"owner-filter-{key}-{suffix}",
            })
        for key in ("a", "b", "c", "d_visible", "e", "unknown"):
            await db.execute(text("""
                INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
                VALUES(:grant_id,:grantee_id,:kb_id,'view','allow')
            """), {
                "grant_id": uuid4(),
                "grantee_id": owner_a,
                "kb_id": kb_ids[key],
            })

    async with signed_actor(factory, store, subjects["a"], secret) as http:
        options = await http.get(ROOT + "/owner-options")
        assert options.status_code == 200, options.text
        items = options.json()["items"]
        assert len([item for item in items if item["label"] == "账号已删除"]) == 1
        assert len([item for item in items if item["label"] == "未知账号"]) == 1
        normal = {item["owner_id"]: item["label"] for item in items if item["owner_status"] == "normal"}
        assert normal == {str(owner_a): "正常用户 A", str(owner_b): "正常用户 B"}
        deleted_option = next(item for item in items if item["owner_status"] == "deleted")
        unknown_option = next(item for item in items if item["owner_status"] == "unknown")
        assert deleted_option["owner_id"] is None and unknown_option["owner_id"] is None
        assert all(not any(str(value) in item["label"] for value in (
            owner_c, owner_d, owner_e, owner_unknown
        )) for item in items)

        deleted = await http.get(ROOT, params={"limit": 100, "owner_status": "deleted"})
        assert deleted.status_code == 200, deleted.text
        deleted_items = deleted.json()["items"]
        assert {item["kb_id"] for item in deleted_items} == {
            str(kb_ids["c"]), str(kb_ids["d_visible"]), str(kb_ids["e"])
        }
        assert all(item["owner_display"] == "账号已删除" and item["owner_id"] is None for item in deleted_items)
        assert str(kb_ids["d_hidden"]) not in {item["kb_id"] for item in deleted_items}

        unknown = await http.get(ROOT, params={"limit": 100, "owner_status": "unknown"})
        assert unknown.status_code == 200
        assert {item["kb_id"] for item in unknown.json()["items"]} == {str(kb_ids["unknown"])}
        assert unknown.json()["items"][0]["owner_display"] == "未知账号"
        assert unknown.json()["items"][0]["owner_id"] is None

        normal_b = await http.get(ROOT, params={"limit": 100, "owner_id": str(owner_b)})
        assert normal_b.status_code == 200
        assert {item["kb_id"] for item in normal_b.json()["items"]} == {str(kb_ids["b"])}
        assert normal_b.json()["items"][0]["owner_id"] == str(owner_b)

        for key in ("c", "d_visible", "e"):
            detail = await http.get(ROOT + "/" + str(kb_ids[key]))
            assert detail.status_code == 200
            assert detail.json()["owner_display"] == "账号已删除"
            assert detail.json()["owner_id"] is None
        unknown_detail = await http.get(ROOT + "/" + str(kb_ids["unknown"]))
        assert unknown_detail.json()["owner_display"] == "未知账号"
        assert unknown_detail.json()["owner_id"] is None

        assert (await http.get(ROOT, params={
            "owner_id": str(owner_b), "owner_status": "deleted"
        })).status_code == 400
        assert (await http.get(ROOT, params={"owner_status": "normal"})).status_code == 400

    async with factory() as db:
        for key, expected in owners.items():
            stored = await db.scalar(text(
                "SELECT owner_id FROM v5_knowledge_bases WHERE kb_id=:kb_id"
            ), {"kb_id": kb_ids[key]})
            assert stored == expected

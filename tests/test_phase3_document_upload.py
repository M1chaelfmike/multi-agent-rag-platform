"""Phase 3 KB-scoped document access and upload-only boundary."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from minio.error import S3Error
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import document_management as document_api
from app.api import documents as legacy_document_api
from app.api import authentication as authentication_api
from app.api import private_assets as private_assets_api
from app.db import bootstrap_runtime as runtime
from app.db import bootstrap_v5 as v5
from app.db.bootstrap_store import Candidate
from app.services.document_stages import (
    DocumentStage, MAX_OPEN_STAGE, StageLocked, require_open_stage,
)
from app.services.document_storage import DocumentBlobStore
from app.services.document_upload import UploadOnlyDocumentService
from app.services.document_update_worker import DocumentUpdateCoordinator
from tests.test_phase2_knowledge_permissions import (
    create_kb, invite, kb_signed_in, set_confidential,
)
from tests.test_v5_assets import store  # noqa: F401 - pytest fixture
from tests.test_v5_identity import HEADERS
from tests.test_v5_user_admin import create_account, ensure_super_admin

DOCUMENTS = "/api/v1/v5/documents"


def integration(test):
    @wraps(test)
    def run(*args, **kwargs):
        database = os.getenv("CDP_S12_TEST_DATABASE", "")
        if not database.startswith("cdp_v5_phase3_"):
            pytest.skip("Requires dedicated Phase 3 integration database")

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
                    await raw.execute("SET lock_timeout='3s'; SET statement_timeout='15s'")

                connection.run_async(check_target)

            try:
                factory = async_sessionmaker(
                    engine, expire_on_commit=False, autoflush=False,
                )
                await test(factory, *args, **kwargs)
            finally:
                await engine.dispose()

        asyncio.run(asyncio.wait_for(execute(), 90))

    signature = inspect.signature(test)
    run.__signature__ = signature.replace(
        parameters=list(signature.parameters.values())[1:]
    )
    return run


class MemoryObject:
    def __init__(self, data: bytes):
        self.data = data

    def stream(self, _block):
        yield self.data

    def close(self):
        pass

    def release_conn(self):
        pass


class FakeMinio:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def stat_object(self, bucket, key):
        if (bucket, key) not in self.objects:
            raise S3Error(
                None, "NoSuchKey", "missing", key, None, None,
                bucket_name=bucket, object_name=key,
            )
        return {"bucket": bucket, "key": key}

    def put_object(self, bucket, key, stream, size, content_type=None, metadata=None):
        data = stream.read()
        assert len(data) == size
        self.objects[(bucket, key)] = data

    def get_object(self, bucket, key):
        if (bucket, key) not in self.objects:
            raise S3Error(
                None, "NoSuchKey", "missing", key, None, None,
                bucket_name=bucket, object_name=key,
            )
        return MemoryObject(self.objects[(bucket, key)])

    def remove_object(self, bucket, key):
        self.objects.pop((bucket, key), None)


@asynccontextmanager
async def phase3_client(factory, store, employee_id, secret, monkeypatch, blobs):
    authentication_api._window = authentication_api.LoginWindow()
    async with kb_signed_in(factory, store, employee_id, secret) as http:
        monkeypatch.setattr(document_api, "blobs", lambda _api: blobs)
        http._transport.app.include_router(legacy_document_api.router, prefix="/api/v1")
        http.headers.update(HEADERS)
        yield http


async def upload(
    http,
    filename: str,
    content: bytes,
    *,
    kb_ids: list[str],
    confidential: bool,
    stage: str = "UPLOAD",
):
    return await http.post(
        DOCUMENTS,
        data={
            "kb_ids": kb_ids,
            "confidential": str(confidential).lower(),
            "target_stage": stage,
        },
        files={"file": (filename, content, "application/pdf" if filename.endswith(".pdf") else "text/markdown")},
    )


async def downstream_counts(factory):
    async with factory() as db:
        return dict((await db.execute(text("""
            SELECT
              (SELECT count(*) FROM v5_document_update_jobs) AS jobs,
              (SELECT count(*) FROM v5_document_processing_entries) AS entries,
              (SELECT count(*) FROM v5_document_markdown_versions) AS markdown,
              (SELECT count(*) FROM v5_chunk_builds) AS builds,
              (SELECT count(*) FROM v5_chunks) AS chunks,
              (SELECT count(*) FROM v5_embeddings) AS embeddings,
              (SELECT count(*) FROM v5_index_version_resources) AS resources,
              (SELECT count(*) FROM v5_dense_index_versions) AS versions
        """))).mappings().one())


@integration
async def test_upload_permissions_atomicity_storage_and_no_downstream(
    factory, store, monkeypatch, tmp_path,
):
    fake = FakeMinio()
    blobs = DocumentBlobStore(
        tmp_path / "blob-root", minio_client=fake,
        bucket="phase3-originals", artifact_bucket="phase3-artifacts",
    )
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    admin, admin_secret = await create_account(factory, super_id, "p3-upload-admin", role="ADMIN")
    other, other_secret = await create_account(factory, super_id, "p3-other-admin", role="ADMIN")
    user, user_secret = await create_account(factory, super_id, "p3-upload-user")

    async with phase3_client(factory, store, admin.employee_id, admin_secret, monkeypatch, blobs) as admin_http:
        own_private = await create_kb(admin_http, f"own-{uuid4().hex}", "private", False)
    async with phase3_client(factory, store, other.employee_id, other_secret, monkeypatch, blobs) as other_http:
        other_private = await create_kb(other_http, f"other-{uuid4().hex}", "private", False)
    async with phase3_client(factory, store, super_employee, super_secret, monkeypatch, blobs) as super_http:
        public = await create_kb(super_http, f"public-{uuid4().hex}", "public", False)

    async with phase3_client(factory, store, user.employee_id, user_secret, monkeypatch, blobs) as user_http:
        denied = await upload(user_http, "user.pdf", b"%PDF-1.4\n%%EOF", kb_ids=[public["kb_id"]], confidential=False)
        assert denied.status_code == 403

    async with phase3_client(factory, store, admin.employee_id, admin_secret, monkeypatch, blobs) as admin_http:
        ordinary = await upload(
            admin_http, "admin.pdf", b"%PDF-1.4\nadmin\n%%EOF",
            kb_ids=[own_private["kb_id"], public["kb_id"]], confidential=False,
        )
        assert ordinary.status_code == 201, ordinary.text
        result = ordinary.json()
        assert result["confidential"] is False
        assert result["target_stage"] == "UPLOAD"
        assert result["upload_status"] == "原始文件已上传，等待后续处理"
        assert set(result["kb_ids"]) == {own_private["kb_id"], public["kb_id"]}

        confidential_denied = await upload(
            admin_http, "secret.pdf", b"%PDF-1.4\nsecret\n%%EOF",
            kb_ids=[own_private["kb_id"]], confidential=True,
        )
        assert confidential_denied.status_code == 403
        atomic_denied = await upload(
            admin_http, "atomic.pdf", b"%PDF-1.4\natomic\n%%EOF",
            kb_ids=[own_private["kb_id"], other_private["kb_id"]], confidential=False,
        )
        assert atomic_denied.status_code == 403
        missing_classification = await admin_http.post(
            DOCUMENTS,
            data={"kb_ids": [own_private["kb_id"]], "target_stage": "UPLOAD"},
            files={"file": ("missing.pdf", b"%PDF-1.4\nmissing\n%%EOF", "application/pdf")},
        )
        assert missing_classification.status_code == 422

    async with phase3_client(factory, store, super_employee, super_secret, monkeypatch, blobs) as super_http:
        before_objects = len(fake.objects)
        locked = await upload(
            super_http, "locked.pdf", b"%PDF-1.4\nlocked\n%%EOF",
            kb_ids=[public["kb_id"]], confidential=True, stage="MARKDOWN",
        )
        assert locked.status_code == 409
        assert len(fake.objects) == before_objects

        original_anchor = UploadOnlyDocumentService._anchor
        async def fail_anchor(*_args, **_kwargs):
            raise document_api.UploadConflict("injected database failure")
        monkeypatch.setattr(UploadOnlyDocumentService, "_anchor", fail_anchor)
        failed = await upload(
            super_http, "compensate.pdf", b"%PDF-1.4\ncompensate\n%%EOF",
            kb_ids=[public["kb_id"]], confidential=False,
        )
        assert failed.status_code == 409
        assert len(fake.objects) == before_objects
        monkeypatch.setattr(UploadOnlyDocumentService, "_anchor", original_anchor)

        md = await upload(
            super_http, "notes.md", b"# raw markdown only\n",
            kb_ids=[public["kb_id"], other_private["kb_id"]], confidential=True,
        )
        assert md.status_code == 201, md.text
        md_result = md.json()
        duplicate = await upload(
            super_http, "notes-copy.md", b"# raw markdown only\n",
            kb_ids=[public["kb_id"]], confidential=False,
        )
        assert duplicate.status_code == 409, duplicate.text
        assert duplicate.json()["detail"] == "DOCUMENT_CONTENT_DUPLICATE"

    async with factory() as db:
        rows = (await db.execute(text("""
            SELECT d.confidential,s.target_stage,s.content_id,o.backend,o.object_key,
                   o.attempt_id,c.domain
              FROM v5_documents d
              JOIN v5_document_source_versions s ON s.document_id=d.document_id
              JOIN contents c ON c.content_id=s.content_id
              JOIN stored_objects o ON o.object_id=c.object_id AND o.generation=c.generation
             WHERE d.document_id=:document
        """), {"document": UUID(md_result["document_id"])})).mappings().one()
        assert rows["confidential"] is True
        assert rows["target_stage"] == "UPLOAD"
        assert rows["backend"] == "minio"
        assert rows["attempt_id"] is None
        assert rows["domain"] == "cdp-document-originals-v1"
        assert fake.objects[("phase3-originals", rows["object_key"])].startswith(b"# raw markdown")
        link_count = await db.scalar(text(
            "SELECT count(*) FROM v5_document_kb_links WHERE document_id=:document AND state='active'"
        ), {"document": UUID(md_result["document_id"])})
        assert link_count == 2
        duplicate_doc_count = await db.scalar(text(
            "SELECT count(*) FROM v5_document_source_versions WHERE content_id=:cid"
        ), {"cid": rows["content_id"]})
        assert duplicate_doc_count == 1

    counts = await downstream_counts(factory)
    assert all(value == 0 for value in counts.values()), counts


@integration
async def test_kb_context_double_confidentiality_and_subresources(
    factory, store, monkeypatch, tmp_path,
):
    fake = FakeMinio()
    blobs = DocumentBlobStore(
        tmp_path / "blob-root", minio_client=fake,
        bucket="phase3-originals", artifact_bucket="phase3-artifacts",
    )
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    qualified_admin, qualified_secret = await create_account(
        factory, super_id, "p3-qualified-admin", role="ADMIN",
    )
    plain_admin, plain_secret = await create_account(
        factory, super_id, "p3-plain-admin", role="ADMIN",
    )
    user, user_secret = await create_account(factory, super_id, "p3-context-user")
    await set_confidential(factory, qualified_admin.user_id)

    async with phase3_client(factory, store, qualified_admin.employee_id, qualified_secret, monkeypatch, blobs) as qualified_http:
        private = await create_kb(qualified_http, f"private-{uuid4().hex}", "private", False)
    async with phase3_client(factory, store, plain_admin.employee_id, plain_secret, monkeypatch, blobs) as plain_http:
        blocked_private = await create_kb(plain_http, f"blocked-{uuid4().hex}", "private", False)
    async with phase3_client(factory, store, super_employee, super_secret, monkeypatch, blobs) as super_http:
        public = await create_kb(super_http, f"public-{uuid4().hex}", "public", False)
        response = await upload(
            super_http, "shared.pdf", b"%PDF-1.4\nshared\n%%EOF",
            kb_ids=[public["kb_id"], private["kb_id"]], confidential=True,
        )
        assert response.status_code == 201, response.text
        document_id = response.json()["document_id"]

    async with phase3_client(factory, store, user.employee_id, user_secret, monkeypatch, blobs) as user_http:
        assert (await user_http.get(f"{DOCUMENTS}/{document_id}")).status_code == 400
        assert (await user_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": blocked_private["kb_id"]},
        )).status_code == 404
        assert (await user_http.get(
            f"{DOCUMENTS}/{document_id}/source-versions", params={"kb_id": public["kb_id"]},
        )).status_code == 404
        public_list = await user_http.get(
            f"/api/v1/v5/kb/{public['kb_id']}/documents",
        )
        assert public_list.status_code == 200
        assert document_id not in {item["document_id"] for item in public_list.json()["items"]}
        await set_confidential(factory, user.user_id)
        detail = await user_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": public["kb_id"]},
        )
        assert detail.status_code == 200, detail.text
        assert detail.json()["knowledge_bases"] == []
        source = await user_http.get(
            f"{DOCUMENTS}/{document_id}/source-versions", params={"kb_id": public["kb_id"]},
        )
        assert source.status_code == 200
        source_id = source.json()[0]["source_version_id"]
        raw = await user_http.get(
            f"{DOCUMENTS}/{document_id}/source-versions/{source_id}/content",
            params={"kb_id": public["kb_id"]},
        )
        assert raw.status_code == 200
        assert raw.content.startswith(b"%PDF-1.4")
        history = await user_http.get(
            f"{DOCUMENTS}/{document_id}/history", params={"kb_id": public["kb_id"]},
        )
        assert history.status_code == 200
        assert history.json()[0]["state"] == "uploaded"
        assert (await user_http.get(DOCUMENTS)).status_code == 403
        assert (await user_http.post(
            f"{DOCUMENTS}/{document_id}/kb/{blocked_private['kb_id']}",
        )).status_code == 403
        assert (await user_http.patch(
            f"{DOCUMENTS}/{document_id}/confidentiality",
            json={
                "confidential": False,
                "kb_id": public["kb_id"],
                "confirm": True,
            },
        )).status_code == 404

    async with phase3_client(factory, store, plain_admin.employee_id, plain_secret, monkeypatch, blobs) as plain_http:
        assert (await plain_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": private["kb_id"]},
        )).status_code == 404
        plain_owned = await upload(
            plain_http, "plain.pdf", b"%PDF-1.4\nplain\n%%EOF",
            kb_ids=[blocked_private["kb_id"]], confidential=False,
        )
        assert plain_owned.status_code == 201, plain_owned.text
        assert (await plain_http.patch(
            f"{DOCUMENTS}/{plain_owned.json()['document_id']}/confidentiality",
            json={
                "confidential": True,
                "kb_id": blocked_private["kb_id"],
                "confirm": True,
            },
        )).status_code == 403

    async with factory() as db:
        processing_doc = await db.scalar(text(
            "SELECT processing_doc_id FROM v5_documents WHERE document_id=:document"
        ), {"document": UUID(document_id)})
        await db.execute(text("""
            INSERT INTO resource_grants(
                grant_id,grantee_id,doc_id,action,effect,rev
            ) VALUES(:grant,:user,:doc,'view','allow',0)
        """), {"grant": uuid4(), "user": user.user_id, "doc": processing_doc})

    async with phase3_client(factory, store, user.employee_id, user_secret, monkeypatch, blobs) as user_http:
        assert (await user_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": blocked_private["kb_id"]},
        )).status_code == 404

    async with phase3_client(factory, store, qualified_admin.employee_id, qualified_secret, monkeypatch, blobs) as qualified_http:
        ordinary_denied = await qualified_http.post(
            f"{DOCUMENTS}/{document_id}/replace",
            data={"kb_id": private["kb_id"], "target_stage": "UPLOAD"},
            files={"file": ("wrong-context.pdf", b"%PDF-1.4\nwrong\n%%EOF", "application/pdf")},
        )
        assert ordinary_denied.status_code == 201
        no_confirm = await qualified_http.patch(
            f"{DOCUMENTS}/{document_id}/confidentiality",
            json={"confidential": False, "kb_id": private["kb_id"], "confirm": False},
        )
        assert no_confirm.status_code == 409
        changed = await qualified_http.patch(
            f"{DOCUMENTS}/{document_id}/confidentiality",
            json={"confidential": False, "kb_id": private["kb_id"], "confirm": True},
        )
        assert changed.status_code == 200, changed.text
        assert changed.json()["confidential"] is False
        removed = await qualified_http.delete(
            f"{DOCUMENTS}/{document_id}/kb/{private['kb_id']}",
        )
        assert removed.status_code == 204

    async with phase3_client(factory, store, user.employee_id, user_secret, monkeypatch, blobs) as user_http:
        assert (await user_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": private["kb_id"]},
        )).status_code == 404
        assert (await user_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": public["kb_id"]},
        )).status_code == 200

    counts = await downstream_counts(factory)
    assert all(value == 0 for value in counts.values()), counts


@integration
async def test_existing_document_candidates_link_scope_and_idempotency(
    factory, store, monkeypatch, tmp_path,
):
    fake = FakeMinio()
    blobs = DocumentBlobStore(
        tmp_path / "blob-root", minio_client=fake,
        bucket="phase3-originals", artifact_bucket="phase3-artifacts",
    )
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    admin, admin_secret = await create_account(
        factory, super_id, "p3-link-admin", role="ADMIN",
    )
    qualified, qualified_secret = await create_account(
        factory, super_id, "p3-link-qualified", role="ADMIN",
    )
    other, other_secret = await create_account(
        factory, super_id, "p3-link-other", role="ADMIN",
    )
    user, user_secret = await create_account(factory, super_id, "p3-link-user")
    await set_confidential(factory, qualified.user_id)
    async with factory() as db:
        baseline_documents = int(await db.scalar(text("SELECT count(*) FROM v5_documents")))
        baseline_sources = int(await db.scalar(
            text("SELECT count(*) FROM v5_document_source_versions"),
        ))
    baseline_downstream = await downstream_counts(factory)

    async with phase3_client(
        factory, store, qualified.employee_id, qualified_secret, monkeypatch, blobs,
    ) as qualified_http:
        qualified_private = await create_kb(
            qualified_http, f"qualified-private-{uuid4().hex}", "private", False,
        )
        qualified_target = await create_kb(
            qualified_http, f"qualified-target-{uuid4().hex}", "private", False,
        )
        confidential_private = await create_kb(
            qualified_http, f"confidential-private-{uuid4().hex}", "private", True,
        )
    async with phase3_client(
        factory, store, admin.employee_id, admin_secret, monkeypatch, blobs,
    ) as admin_http:
        admin_private = await create_kb(
            admin_http, f"admin-private-{uuid4().hex}", "private", False,
        )
        admin_target = await create_kb(
            admin_http, f"admin-target-{uuid4().hex}", "private", False,
        )
    async with phase3_client(
        factory, store, other.employee_id, other_secret, monkeypatch, blobs,
    ) as other_http:
        other_private = await create_kb(
            other_http, f"other-private-{uuid4().hex}", "private", False,
        )
    async with phase3_client(
        factory, store, super_employee, super_secret, monkeypatch, blobs,
    ) as super_http:
        public = await create_kb(
            super_http, f"public-{uuid4().hex}", "public", False,
        )
        tag = uuid4().hex
        public_doc = await upload(
            super_http, "public.pdf", f"%PDF-1.4\npublic-{tag}\n%%EOF".encode(),
            kb_ids=[public["kb_id"]], confidential=False,
        )
        confidential_doc = await upload(
            super_http, "confidential.pdf", f"%PDF-1.4\nconfidential-{tag}\n%%EOF".encode(),
            kb_ids=[public["kb_id"]], confidential=True,
        )
        shared_doc = await upload(
            super_http, "shared.pdf", f"%PDF-1.4\nshared-{tag}\n%%EOF".encode(),
            kb_ids=[public["kb_id"], other_private["kb_id"]], confidential=False,
        )
        unlinked_doc = await upload(
            super_http, "unlinked.pdf", f"%PDF-1.4\nunlinked-{tag}\n%%EOF".encode(),
            kb_ids=[public["kb_id"]], confidential=False,
        )
        for response in (public_doc, confidential_doc, shared_doc, unlinked_doc):
            assert response.status_code == 201, response.text
        unlinked_id = unlinked_doc.json()["document_id"]
        assert (await super_http.delete(
            f"{DOCUMENTS}/{unlinked_id}/kb/{public['kb_id']}",
        )).status_code == 204
        unlinked_id = UUID(unlinked_id)
        public_id = UUID(public_doc.json()["document_id"])
        confidential_id = UUID(confidential_doc.json()["document_id"])
        shared_id = UUID(shared_doc.json()["document_id"])

    async with phase3_client(
        factory, store, admin.employee_id, admin_secret, monkeypatch, blobs,
    ) as admin_http:
        admin_doc = await upload(
            admin_http, "admin.pdf", f"%PDF-1.4\nadmin-{tag}\n%%EOF".encode(),
            kb_ids=[admin_private["kb_id"]], confidential=False,
        )
        assert admin_doc.status_code == 201, admin_doc.text
        admin_id = UUID(admin_doc.json()["document_id"])
    async with phase3_client(
        factory, store, qualified.employee_id, qualified_secret, monkeypatch, blobs,
    ) as qualified_http:
        qualified_doc = await upload(
            qualified_http, "qualified.pdf", f"%PDF-1.4\nqualified-{tag}\n%%EOF".encode(),
            kb_ids=[qualified_private["kb_id"]], confidential=False,
        )
        assert qualified_doc.status_code == 201, qualified_doc.text
        qualified_id = UUID(qualified_doc.json()["document_id"])
    async with phase3_client(
        factory, store, other.employee_id, other_secret, monkeypatch, blobs,
    ) as other_http:
        other_doc = await upload(
            other_http, "other.pdf", f"%PDF-1.4\nother-{tag}\n%%EOF".encode(),
            kb_ids=[other_private["kb_id"]], confidential=False,
        )
        assert other_doc.status_code == 201, other_doc.text
        other_id = UUID(other_doc.json()["document_id"])

    objects_after_upload = len(fake.objects)
    async with factory() as db:
        stored_objects_after_upload = int(await db.scalar(text(
            "SELECT count(*) FROM stored_objects WHERE backend='minio'",
        )))
    created_ids = {
        public_id, confidential_id, shared_id, unlinked_id,
        admin_id, qualified_id, other_id,
    }
    candidate_path = f"/api/v1/v5/kb/{admin_target['kb_id']}/document-candidates"

    async with phase3_client(
        factory, store, super_employee, super_secret, monkeypatch, blobs,
    ) as super_http:
        candidates = await super_http.get(candidate_path, params={"limit": 100})
        assert candidates.status_code == 200, candidates.text
        data = candidates.json()
        visible = {UUID(item["document_id"]) for item in data["items"]}
        assert (visible & created_ids) == created_ids
        assert all(set(item) == {
            "document_id", "name", "display_title", "extension", "size_bytes",
            "confidential", "latest_source_revision", "updated_at",
        } for item in data["items"])
        assert all(item["display_title"] == item["name"] for item in data["items"]
                   if UUID(item["document_id"]) in created_ids)
        assert (await super_http.post(
            f"{DOCUMENTS}/{unlinked_id}/kb/{other_private['kb_id']}",
        )).json()["state"] == "linked"

    async with phase3_client(
        factory, store, admin.employee_id, admin_secret, monkeypatch, blobs,
    ) as admin_http:
        assert (await admin_http.get(DOCUMENTS)).status_code == 403
        candidates = await admin_http.get(candidate_path, params={"limit": 100})
        assert candidates.status_code == 200, candidates.text
        visible = {UUID(item["document_id"]) for item in candidates.json()["items"]}
        assert (visible & created_ids) == {public_id, admin_id}
        assert (await admin_http.get(
            f"/api/v1/v5/kb/{other_private['kb_id']}/document-candidates",
        )).status_code == 404
        assert (await admin_http.get(
            f"/api/v1/v5/kb/{confidential_private['kb_id']}/document-candidates",
        )).status_code == 404

        linked = await admin_http.post(
            f"{DOCUMENTS}/{public_id}/kb/{admin_target['kb_id']}",
        )
        assert linked.status_code == 200, linked.text
        assert linked.json()["state"] == "linked"
        repeated = await admin_http.post(
            f"{DOCUMENTS}/{public_id}/kb/{admin_target['kb_id']}",
        )
        assert repeated.status_code == 200, repeated.text
        assert repeated.json()["state"] == "already_linked"

        first, second = await asyncio.gather(
            admin_http.post(f"{DOCUMENTS}/{admin_id}/kb/{admin_target['kb_id']}"),
            admin_http.post(f"{DOCUMENTS}/{admin_id}/kb/{admin_target['kb_id']}"),
        )
        assert [first.status_code, second.status_code] == [200, 200]
        assert sorted([first.json()["state"], second.json()["state"]]) == [
            "already_linked", "linked",
        ]
        for denied_id in (shared_id, unlinked_id, confidential_id):
            denied = await admin_http.post(
                f"{DOCUMENTS}/{denied_id}/kb/{admin_target['kb_id']}",
            )
            assert denied.status_code == 404, denied.text

    async with phase3_client(
        factory, store, qualified.employee_id, qualified_secret, monkeypatch, blobs,
    ) as qualified_http:
        qualified_candidates = await qualified_http.get(
            f"/api/v1/v5/kb/{qualified_target['kb_id']}/document-candidates",
            params={"limit": 100},
        )
        assert qualified_candidates.status_code == 200, qualified_candidates.text
        visible = {
            UUID(item["document_id"]) for item in qualified_candidates.json()["items"]
        }
        assert (visible & created_ids) == {confidential_id, qualified_id}
        linked = await qualified_http.post(
            f"{DOCUMENTS}/{confidential_id}/kb/{qualified_target['kb_id']}",
        )
        assert linked.status_code == 200, linked.text
        assert linked.json()["state"] == "linked"
        detail = await qualified_http.get(
            f"{DOCUMENTS}/{confidential_id}",
            params={"kb_id": qualified_target["kb_id"]},
        )
        assert detail.status_code == 200, detail.text
        assert detail.json()["confidential"] is True

    async with phase3_client(
        factory, store, admin.employee_id, admin_secret, monkeypatch, blobs,
    ) as admin_http:
        removed = await admin_http.delete(
            f"{DOCUMENTS}/{public_id}/kb/{admin_target['kb_id']}",
        )
        assert removed.status_code == 204

    async with phase3_client(
        factory, store, user.employee_id, user_secret, monkeypatch, blobs,
    ) as user_http:
        assert (await user_http.get(
            f"/api/v1/v5/kb/{public['kb_id']}/document-candidates",
        )).status_code == 403
        assert (await user_http.post(
            f"{DOCUMENTS}/{public_id}/kb/{public['kb_id']}",
        )).status_code == 403

    assert len(fake.objects) == objects_after_upload
    async with factory() as db:
        assert await db.scalar(text("SELECT count(*) FROM v5_documents")) == baseline_documents + 7
        assert await db.scalar(
            text("SELECT count(*) FROM v5_document_source_versions"),
        ) == baseline_sources + 7
        assert await db.scalar(text(
            "SELECT count(*) FROM stored_objects WHERE backend='minio'",
        )) == stored_objects_after_upload
        assert await db.scalar(text(
            "SELECT count(*) FROM v5_document_kb_links "
            "WHERE document_id=:document AND kb_id=:kb AND state='active'"
        ), {"document": admin_id, "kb": admin_target["kb_id"]}) == 1
        assert await db.scalar(text(
            "SELECT state FROM v5_document_kb_links "
            "WHERE document_id=:document AND kb_id=:kb"
        ), {"document": public_id, "kb": admin_target["kb_id"]}) == "removing"
        assert await db.scalar(text(
            "SELECT count(*) FROM v5_document_kb_links "
            "WHERE document_id=:document AND state='active'"
        ), {"document": public_id}) == 1
        assert bool(await db.scalar(text(
            "SELECT confidential FROM v5_documents WHERE document_id=:document"
        ), {"document": confidential_id})) is True
        assert bool(await db.scalar(text(
            "SELECT confidential FROM v5_knowledge_bases WHERE kb_id=:kb"
        ), {"kb": qualified_target["kb_id"]})) is False
    assert await downstream_counts(factory) == baseline_downstream


@integration
async def test_replacement_stage_locks_and_worker_guard(
    factory, store, monkeypatch, tmp_path,
):
    fake = FakeMinio()
    blobs = DocumentBlobStore(
        tmp_path / "blob-root", minio_client=fake,
        bucket="phase3-originals", artifact_bucket="phase3-artifacts",
    )
    _, super_employee, super_secret = await ensure_super_admin(factory)
    async with phase3_client(factory, store, super_employee, super_secret, monkeypatch, blobs) as super_http:
        public = await create_kb(super_http, f"replace-{uuid4().hex}", "public", False)
        created = await upload(
            super_http, "v1.md", b"# v1\n", kb_ids=[public["kb_id"]], confidential=False,
        )
        assert created.status_code == 201, created.text
        document_id = created.json()["document_id"]
        links_before = await super_http.get(
            f"{DOCUMENTS}/{document_id}", params={"kb_id": public["kb_id"]},
        )
        assert links_before.status_code == 200

        rejected = await super_http.post(
            f"{DOCUMENTS}/{document_id}/replace",
            data={"target_stage": "CHUNK"},
            files={"file": ("v2.md", b"# v2 rejected\n", "text/markdown")},
        )
        assert rejected.status_code == 409
        replaced = await super_http.post(
            f"{DOCUMENTS}/{document_id}/replace",
            data={"target_stage": "UPLOAD"},
            files={"file": ("v2.md", b"# v2\n", "text/markdown")},
        )
        assert replaced.status_code == 201, replaced.text
        assert replaced.json()["document_id"] == document_id

        versions = await super_http.get(
            f"{DOCUMENTS}/{document_id}/source-versions",
        )
        assert versions.status_code == 200
        assert [item["revision"] for item in versions.json()] == [2, 1]
        assert all(item["target_stage"] == "UPLOAD" for item in versions.json())
        detail = await super_http.get(f"{DOCUMENTS}/{document_id}")
        assert detail.json()["latest_source_revision"] == 2
        assert len(detail.json()["knowledge_bases"]) == 1

        assert (await super_http.get(
            f"{DOCUMENTS}/{document_id}/markdown-versions",
        )).status_code == 409
        assert (await super_http.get(
            f"{DOCUMENTS}/{document_id}/chunks", params={"chunker_id": "cdp_native"},
        )).status_code == 409
        assert (await super_http.post(
            "/api/v1/v5/documents/bulk-update",
        )).status_code == 409
        assert (await super_http.post(
            f"{DOCUMENTS}/{document_id}/retry",
        )).status_code == 409
        legacy = await super_http.post(
            "/api/v1/documents/upload",
            files=[("files", ("legacy.pdf", b"%PDF-1.4\nlegacy\n%%EOF", "application/pdf"))],
        )
        assert legacy.status_code == 409

    assert await DocumentUpdateCoordinator(None, None, blobs, adapter=None).run_once() is False
    counts = await downstream_counts(factory)
    assert all(value == 0 for value in counts.values()), counts


def test_stage_contract_and_migration_are_upload_only():
    from app.db import bootstrap_postgres as pg

    head, fingerprints = pg.schema_contract()
    assert head == max(fingerprints) and head >= "20261218_0041"
    assert fingerprints["20261217_0035"] == (
        "179c37acab99d29e39e503a51718a0f60549abe4e3b1642ba30e90b09737b9b4"
    )
    assert MAX_OPEN_STAGE == DocumentStage.UPLOAD
    assert require_open_stage(DocumentStage.UPLOAD) == DocumentStage.UPLOAD
    for stage in tuple(DocumentStage)[1:]:
        with pytest.raises(StageLocked):
            require_open_stage(stage)
    migration = Path("alembic/versions/20261216_0034_document_upload_foundation.py").read_text(
        encoding="utf8",
    )
    assert "ADD COLUMN confidential boolean NOT NULL" in migration
    assert "DEFAULT" not in migration
    assert "ADD COLUMN target_stage text NOT NULL" in migration
    assert "PUBLISHED" in migration


def test_v5_document_routes_admitted_in_managed_runtime():
    from app.api.infrastructure_runtime import dependencies

    doc_id = "00000000-0000-0000-0000-000000000001"
    kb_id = "00000000-0000-0000-0000-000000000002"
    sv_id = "00000000-0000-0000-0000-000000000003"
    assert dependencies("POST", "/api/v1/v5/documents") == ("minio",)
    assert dependencies("POST", f"/api/v1/v5/documents/{doc_id}/replace") == ("minio",)
    assert dependencies("POST", f"/api/v1/v5/documents/{doc_id}/kb/{kb_id}") == ()
    assert dependencies("DELETE", f"/api/v1/v5/documents/{doc_id}/kb/{kb_id}") == ()
    assert dependencies("PATCH", f"/api/v1/v5/documents/{doc_id}/confidentiality") == ()
    assert dependencies("DELETE", f"/api/v1/v5/documents/{doc_id}") == ()
    assert dependencies("POST", f"/api/v1/v5/document-deletions/{sv_id}/retry") == ()
    assert dependencies("GET", f"/api/v1/v5/documents/{doc_id}/source-versions/{sv_id}/content") == ("minio",)
    assert dependencies("POST", "/api/v1/v5/retrieval/search") == ("milvus",)


@integration
async def test_global_sha256_deduplication_upload_replace_and_concurrency(
    factory, store, monkeypatch, tmp_path,
):
    from hashlib import sha256

    fake = FakeMinio()
    blobs = DocumentBlobStore(
        tmp_path / "dedup-blobs", minio_client=fake,
        bucket="phase3-originals", artifact_bucket="phase3-artifacts",
    )
    super_id, super_employee, super_secret = await ensure_super_admin(factory)
    admin_a, secret_a = await create_account(factory, super_id, "p3-dedup-a", role="ADMIN")
    admin_b, secret_b = await create_account(factory, super_id, "p3-dedup-b", role="ADMIN")
    await set_confidential(factory, admin_a.user_id)

    async with phase3_client(factory, store, admin_a.employee_id, secret_a, monkeypatch, blobs) as http_a:
        kb_a_secret = await create_kb(http_a, f"dedup-secret-{uuid4().hex}", "private", True)
        payload_a = f"# unique-alpha-{uuid4().hex}\n".encode("utf8")
        res_a = await upload(
            http_a, "alpha-original.md", payload_a,
            kb_ids=[kb_a_secret["kb_id"]], confidential=True,
        )
        assert res_a.status_code == 201, res_a.text
        doc_a = res_a.json()

    minio_before = len(fake.objects)
    async with factory() as db:
        docs_before = int(await db.scalar(text("SELECT count(*) FROM v5_documents")))
        sv_before = int(await db.scalar(text("SELECT count(*) FROM v5_document_source_versions")))
        links_before = int(await db.scalar(text("SELECT count(*) FROM v5_document_kb_links")))

    # Cross-admin, cross-KB, Confidential -> 409 with zero metadata leakage & zero writes
    async with phase3_client(factory, store, admin_b.employee_id, secret_b, monkeypatch, blobs) as http_b:
        kb_b = await create_kb(http_b, f"dedup-b-{uuid4().hex}", "private", False)
        dup_cross = await upload(
            http_b, "completely-different.md", payload_a,
            kb_ids=[kb_b["kb_id"]], confidential=False,
        )
        assert dup_cross.status_code == 409, dup_cross.text
        body = dup_cross.text
        assert dup_cross.json()["detail"] == "DOCUMENT_CONTENT_DUPLICATE"
        for forbidden in (
            doc_a["document_id"], "alpha-original.md", kb_a_secret["kb_id"],
            kb_a_secret["name"], sha256(payload_a).hexdigest(),
        ):
            assert forbidden not in body

        # Modified by 1 char -> allowed
        payload_b = payload_a + b"!"
        res_b = await upload(
            http_b, "alpha-modified.md", payload_b,
            kb_ids=[kb_b["kb_id"]], confidential=False,
        )
        assert res_b.status_code == 201, res_b.text
        doc_b = res_b.json()

        # Replace Doc B with Doc A's content -> 409
        rep_cross = await http_b.post(
            f"{DOCUMENTS}/{doc_b['document_id']}/replace",
            headers=HEADERS,
            files={"file": ("swap.md", payload_a, "text/markdown")},
            data={"target_stage": "UPLOAD", "kb_id": kb_b["kb_id"]},
        )
        assert rep_cross.status_code == 409
        assert rep_cross.json()["detail"] == "DOCUMENT_CONTENT_DUPLICATE"

    assert len(fake.objects) == minio_before + 1  # only payload_b added
    async with factory() as db:
        assert int(await db.scalar(text("SELECT count(*) FROM v5_documents"))) == docs_before + 1
        assert int(await db.scalar(text("SELECT count(*) FROM v5_document_source_versions"))) == sv_before + 1
        assert int(await db.scalar(text("SELECT count(*) FROM v5_document_kb_links"))) == links_before + 1

    # Replace same as current -> 409 DOCUMENT_CONTENT_SAME_AS_CURRENT;
    # Replace with new -> 201 V2; Replace back to V1 -> 409 DOCUMENT_CONTENT_DUPLICATE;
    # Upload V1 as new -> 409 DOCUMENT_CONTENT_DUPLICATE
    payload_a2 = f"# unique-alpha-v2-{uuid4().hex}\n".encode("utf8")
    async with phase3_client(factory, store, admin_a.employee_id, secret_a, monkeypatch, blobs) as http_a:
        rep_same = await http_a.post(
            f"{DOCUMENTS}/{doc_a['document_id']}/replace",
            headers=HEADERS,
            files={"file": ("same.md", payload_a, "text/markdown")},
            data={"target_stage": "UPLOAD", "kb_id": kb_a_secret["kb_id"]},
        )
        assert rep_same.status_code == 409
        assert rep_same.json()["detail"] == "DOCUMENT_CONTENT_SAME_AS_CURRENT"

        rep_v2 = await http_a.post(
            f"{DOCUMENTS}/{doc_a['document_id']}/replace",
            headers=HEADERS,
            files={"file": ("v2.md", payload_a2, "text/markdown")},
            data={"target_stage": "UPLOAD", "kb_id": kb_a_secret["kb_id"]},
        )
        assert rep_v2.status_code == 201, rep_v2.text

        rep_hist = await http_a.post(
            f"{DOCUMENTS}/{doc_a['document_id']}/replace",
            headers=HEADERS,
            files={"file": ("back.md", payload_a, "text/markdown")},
            data={"target_stage": "UPLOAD", "kb_id": kb_a_secret["kb_id"]},
        )
        assert rep_hist.status_code == 409
        assert rep_hist.json()["detail"] == "DOCUMENT_CONTENT_DUPLICATE"

        up_hist = await upload(
            http_a, "reupload-v1.md", payload_a,
            kb_ids=[kb_a_secret["kb_id"]], confidential=True,
        )
        assert up_hist.status_code == 409
        assert up_hist.json()["detail"] == "DOCUMENT_CONTENT_DUPLICATE"

    # Logically deleted / 0-KB doc still participates in dedup
    async with factory() as db:
        await db.execute(text(
            "UPDATE v5_documents SET state='deleting' WHERE document_id=:doc"
        ), {"doc": UUID(doc_a["document_id"])})
        await db.commit()
    async with phase3_client(factory, store, super_employee, super_secret, monkeypatch, blobs) as super_http:
        unlink_resp = await super_http.delete(
            f"{DOCUMENTS}/{doc_b['document_id']}/kb/{kb_b['kb_id']}",
            headers=HEADERS,
        )
        assert unlink_resp.status_code == 204
        up_deleted = await upload(
            super_http, "deleted-dup.md", payload_a2,
            kb_ids=[kb_b["kb_id"]], confidential=False,
        )
        assert up_deleted.status_code == 409
        up_zero_kb = await upload(
            super_http, "zero-kb-dup.md", payload_b,
            kb_ids=[kb_b["kb_id"]], confidential=False,
        )
        assert up_zero_kb.status_code == 409

        # Concurrent uploads of identical content -> strictly 1 succeeds, 1 gets 409
        race_payload = f"# race-payload-{uuid4().hex}\n".encode("utf8")
        r1, r2 = await asyncio.gather(
            upload(super_http, "race1.md", race_payload, kb_ids=[kb_b["kb_id"]], confidential=False),
            upload(super_http, "race2.md", race_payload, kb_ids=[kb_b["kb_id"]], confidential=False),
        )
        assert sorted((r1.status_code, r2.status_code)) == [201, 409]
        winner_id = (r1 if r1.status_code == 201 else r2).json()["document_id"]
        loser = r2 if r1.status_code == 201 else r1
        assert loser.json()["detail"] == "DOCUMENT_CONTENT_DUPLICATE"

        # Concurrent replace + upload of identical content -> strictly 1 succeeds
        race_replace = f"# race-replace-{uuid4().hex}\n".encode("utf8")
        c_up, c_rep = await asyncio.gather(
            upload(super_http, "cu.md", race_replace, kb_ids=[kb_b["kb_id"]], confidential=False),
            super_http.post(
                f"{DOCUMENTS}/{winner_id}/replace",
                headers=HEADERS,
                files={"file": ("cr.md", race_replace, "text/markdown")},
                data={"target_stage": "UPLOAD", "kb_id": kb_b["kb_id"]},
            ),
        )
        assert sorted((c_up.status_code, c_rep.status_code)) == [201, 409]

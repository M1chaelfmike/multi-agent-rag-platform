"""Full HTTP/Worker integration on the internal PG17 fixture, model transport stubbed."""
import os
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.services import document_ai_generation as generation
from app.services.document_ai_read import version_titles
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from tests.s81_pg_fixture import prepare
from tests.test_phase2_knowledge_permissions import create_kb
from tests.test_phase3_document_upload import DOCUMENTS, FakeMinio, upload
from tests.test_phase4_pipeline_task_center import phase4_client
from tests.test_s83_document_ai_jobs import CARD, mock_chat
from tests.test_v5_assets import store  # noqa: F401
from tests.test_v5_user_admin import ensure_super_admin


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("CDP_S81_TEST") != "cdp-s81a-pg", reason="disposable PG17 required")
async def test_backfill_edit_search_recovery_and_version_switch(store, monkeypatch):
    database = await prepare(use_upgrade=True)
    url = f"postgresql+asyncpg://cdp_v5_app@cdp-s81a-pg/{database}"
    app = create_async_engine(url)
    worker = create_async_engine(url.replace("cdp_v5_app@", "cdp_v5_worker@"))
    migration = create_async_engine(url.replace("cdp_v5_app@", "cdp_v5_migrator@"))
    sessions = async_sessionmaker(app, expire_on_commit=False)
    workers = async_sessionmaker(worker, expire_on_commit=False)
    blobs = DocumentBlobStore(store.root, minio_client=FakeMinio(), bucket="originals", artifact_bucket="artifacts")
    runner = DocumentUpdateCoordinator(workers, store, blobs, adapter=None)
    sent = mock_chat(monkeypatch)
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "MARKDOWN")
    try:
        _, employee, secret = await ensure_super_admin(sessions)
        async with sessions.begin() as db:
            await runner._internal_service(db)
        async with phase4_client(sessions, store, employee, secret, monkeypatch, blobs) as http:
            kb_id = (await create_kb(http, "Wetlands", "private", False))["kb_id"]
            other = (await create_kb(http, "Other", "private", False))["kb_id"]
            original = "e4a9120b684988fe163fbe32a9a74a64.md"
            content = b"# Coastal wetland survey\n\nMethods for mapping seasonal variation in coastal plant cover across transects."
            uploaded = await upload(http, original, content, kb_ids=[kb_id], confidential=False, stage="MARKDOWN")
            assert uploaded.status_code == 201, uploaded.text
            doc = uploaded.json()["document_id"]
            path = f"{DOCUMENTS}/{doc}"

            async def batch(mode="missing", preview=False):
                r = await http.post(f"{DOCUMENTS}/ai-info/batch", json=dict(
                    document_ids=[doc, doc], dry_run=preview, mode=mode))
                assert r.status_code == 200, r.text
                assert r.json()["total"] == 1
                return r.json()["items"][0]

            async def detail():
                r = await http.get(path)
                assert r.status_code == 200, r.text
                assert r.json()["name"] == original
                return r.json()["ai_info"]

            async def save(card, status=200, **fields):
                r = await http.patch(path+"/ai-info", json=dict(
                    revision=card["revision"], markdown_version_id=card["markdown_version_id"], **fields))
                assert r.status_code == status, r.text
                return r.json()

            assert (await batch())["reason"] == "NO_MARKDOWN"
            assert await runner.run_once() is True and not sent
            initial = await detail()
            assert not initial["title"] and initial["status"] == "missing"
            assert (await batch(preview=True))["reason"] is None
            assert not await runner.run_once()
            assert (await batch())["job_id"]
            assert (await batch())["reason"] == "IN_PROGRESS"
            send = generation.generate

            async def edit_in_flight(*args, **kwargs):
                result = await send(*args, **kwargs)
                await save(initial, title="手工标题")
                return result

            monkeypatch.setattr(generation, "generate", edit_in_flight)
            assert await runner.run_once() is True
            card = await detail()
            assert card["protected_fields"] == ["title"] and card["title"] == "手工标题"
            assert card["keywords"] == CARD["keywords"] and card["description"] == CARD["description"]
            await save(initial, status=409, title="stale")
            assert (await batch())["reason"] == "COMPLETE" and len(sent) == 1
            for url in (DOCUMENTS, f"/api/v1/v5/kb/{kb_id}/documents", f"/api/v1/v5/kb/{other}/document-candidates"):
                for query in ("手工", CARD["title"], original):
                    r = await http.get(url, params={"q": query, "limit": 1})
                    assert r.status_code == 200, r.text
                    assert r.json()["total"] == 1 and r.json()["items"][0]["display_title"] == "手工标题", (url, query)
            assert (await http.post(path+f"/kb/{other}")).status_code == 200
            assert (await http.get(path, params=dict(kb_id=other))).json()["ai_info"] == card
            card = await save(card, description="摘要", keywords=["A", "A", "B"])
            assert card["keywords"] == ["A", "B"] and (await batch("regenerate"))["reason"] == "PROTECTED"
            card = await save(card, title=None)
            assert card["title"] == CARD["title"] and card["description"] == "摘要"

            async def failure(*args, **kwargs):
                await send(*args, **kwargs)
                raise RuntimeError("TIMEOUT")

            monkeypatch.setattr(generation, "generate", failure)
            assert (await batch("regenerate"))["job_id"]
            assert await runner.run_once() is False
            # An older worker can report a later wall clock. Run order remains authoritative.
            async with migration.begin() as fixture:
                await fixture.execute(text("""
                    UPDATE v5_document_ai_runs SET created_at=now()+interval '1 day'
                     WHERE result IS NOT NULL
                """))
            card = await detail()
            assert card["title"] == CARD["title"] and card["status"] == "failed"
            assert (await batch())["reason"] == "COMPLETE" and len(sent) == 2

            async def restrict(value):
                r = await http.patch(path+"/confidentiality", json=dict(confidential=value, confirm=True))
                assert r.status_code == 200, r.text

            assert (await batch("regenerate"))["job_id"]
            await restrict(True)
            assert await runner.run_once() is False and len(sent) == 2
            assert (await batch("regenerate"))["reason"] == "RESTRICTED"
            await restrict(False)

            async def revoked(*args, **kwargs):
                await send(*args, **kwargs)
                await restrict(True)
                return {**CARD, "title": "must never appear"}

            monkeypatch.setattr(generation, "generate", revoked)
            assert (await batch("regenerate"))["job_id"]
            assert await runner.run_once() is False and len(sent) == 3
            assert (await detail())["title"] == CARD["title"]
            await restrict(False)
            replacement = await http.post(path+"/replace", data={"target_stage": "UPLOAD"},
                                          files={"file": ("new.md", b"# Replacement\n", "text/markdown")})
            assert replacement.status_code == 201, replacement.text
            updated = (await http.get(path)).json()["ai_info"]
            assert updated["status"] == "stale" and not updated["title"] and updated["description"] == "摘要"
            assert (await batch())["reason"] == "NO_MARKDOWN"
            key = UUID(doc), UUID(card["markdown_version_id"])
            async with sessions() as db:
                assert (await version_titles(db, [dict(document_id=key[0], markdown_id=key[1])]))[key] == CARD["title"]
                assert not await db.scalar(text("SELECT EXISTS (SELECT FROM v5_chunks)"))

            # Leave the deletion plan pending. The original SA can distinguish this
            # tombstone from an unrelated inaccessible ID without dispatching a job.
            async def pause_purge(self, job_id):
                pass

            monkeypatch.setattr("app.services.document_deletion.DocumentDeletionService.progress", pause_purge)
            monkeypatch.setattr("app.api.document_management.factory", lambda: sessions)
            removed = await http.delete(path)
            assert removed.status_code == 202, removed.text
            assert (await batch(preview=True))["reason"] == "DELETED"
            assert (await batch())["reason"] == "DELETED"
            doc = "00000000-0000-0000-0000-000000000001"
            assert (await batch(preview=True))["reason"] == "FORBIDDEN"
            assert len(sent) == 3
    finally:
        await migration.dispose()
        await worker.dispose()
        await app.dispose()

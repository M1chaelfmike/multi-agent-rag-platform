"""Live authorization, ASGI, journal and current publication on the disposable S8.2 PG17 network."""
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from tests.test_v5_assets import store  # noqa: F401 - pytest fixture
from sqlalchemy import text

from app.api import document_management, knowledge, private_assets
from app.services.task_center import enqueue_document_ai
from app.services.workflow.runtime import Runtime
from tests.fixtures.s82_corpus import seed_document
from tests.fixtures.s82_server import DEFAULT_REPORTS, INVENTORY_REPORTS, harness, inventory_library
from tests.test_s82_acceptance import OPTIONS, SINGLE, client, finished, pytestmark, read, submit, wait

QUESTION = "当前有什么知识库 ，每个知识库有多少文档？"
NAME = "MMLongBench-Doc"


@pytest_asyncio.fixture(loop_scope="module")
async def lab(request):
    # Each case mutates grants, publications or routers. Do not leak a patched plan to the native test.
    async with harness(reports=getattr(request, "param", DEFAULT_REPORTS)) as (app, corpus):
        corpus.app, corpus.host = app, app.state.workflow_host
        async with client(app, corpus.admin) as admin:
            corpus.client = admin
            yield corpus


async def ask(lab, question, expected, *, actor=None):
    for mode in ("workflow", "agents"):
        async with client(lab.app, actor or lab.admin) as session:
            ctx = SimpleNamespace(**{**vars(lab), "client": session})
            path = await submit(ctx, body=dict(question=question, overrides=dict(OPTIONS, mode=mode)))
            run, nodes = await finished(ctx, path)
            answer = run["result"]["answer"]
            assert expected == answer, (mode, answer)
            assert run["usage"]["attempts"] == 0 and not lab.model.calls.get(path[5:])
            assert not any(n["node_key"] in ("research", "retrieval") and n["status"] == "completed" for n in nodes)
            assert (await read(ctx, path))["result"]["answer"] == answer
            if question == QUESTION:
                print(mode, answer)
    return path


async def management(lab, actor, total):
    async with client(lab.app, actor) as session:
        page = await session.get(f"https://s82/api/v1/v5/kb/{lab.kb}/documents?limit=1")
        kb = await session.get(f"https://s82/api/v1/knowledge/{lab.kb}")
        assert page.status_code == kb.status_code == 200
        assert len(page.json()["items"]) == 1
        assert page.json()["total"] == kb.json()["document_count"] == total
        if actor == lab.sa:
            files = await session.get("https://s82/api/v1/v5/documents?limit=1")
            assert files.status_code == 200 and len(files.json()["items"]) == 1
            assert files.json()["total"] == total
            print("file management / KB documents / KB detail", total)


@pytest.mark.parametrize("lab", [INVENTORY_REPORTS], indirect=True)
async def test_variable_counts_and_acl(lab):
    lab.app.dependency_overrides[private_assets.storage] = lambda: None
    for module in (document_management, knowledge):
        lab.app.include_router(module.router, prefix="/api/v1")
    await inventory_library(lab)
    await management(lab, lab.sa, 35)
    await management(lab, lab.admin, 35)
    expected = f"当前可访问 1 个知识库。{NAME} 有 35 份文档。"
    await ask(lab, QUESTION, expected, actor=lab.sa)
    await ask(lab, "每个知识库有多少文档，其中可检索的有多少？",
              f"当前可访问 1 个知识库。{NAME} 有 35 份文档，其中 35 份可检索。", actor=lab.sa)
    await ask(lab, QUESTION, expected)
    await ask(lab, "我能看到哪些知识库？各库分别有几篇文件？", expected)
    await ask(lab, "列出知识库名称", f"当前可访问 1 个知识库。{NAME}。")
    for question in (f"知识库 {NAME} 有多少份文档？", f"{NAME} 里有几份文件？"):
        await ask(lab, question, f"当前匹配 1 个知识库。{NAME} 有 35 份文档。")
    pending, source = await seed_document(lab.factory, lab.admin.principal_id, lab.kb, name="pending.pdf")
    await management(lab, lab.sa, 36)
    await management(lab, lab.admin, 36)
    await ask(lab, QUESTION, expected.replace("35", "36"), actor=lab.sa)
    await ask(lab, "每个知识库有多少文档，其中可检索的有多少？",
              f"当前可访问 1 个知识库。{NAME} 有 36 份文档，其中 35 份可检索。", actor=lab.sa)
    before = await ask(lab, QUESTION, expected.replace("35", "36"))
    await ask(lab, "各知识库有多少可检索文档？", expected.replace("份文档", "份可检索文档"))
    await ask(lab, "每个知识库有多少文档，其中可检索的有多少？",
              f"当前可访问 1 个知识库。{NAME} 有 36 份文档，其中 35 份可检索。")
    # Grant a second ADMIN only this KB and deny a document. Hide a different confidential one.
    async with lab.factory.begin() as db:
        await db.execute(text("""UPDATE resource_grants SET revoked_at=now() WHERE grantee_id=:other"""),
                         dict(other=lab.other.principal_id))
        await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
            VALUES(gen_random_uuid(),:other,:kb,'view','allow')"""), dict(kb=lab.kb, other=lab.other.principal_id))
        await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
            SELECT gen_random_uuid(),:other,processing_doc_id,'view','deny' FROM v5_documents
            WHERE document_id=:doc"""), dict(doc=lab.documents["样本1"], other=lab.other.principal_id))
        await db.execute(text("UPDATE v5_documents SET confidential=true WHERE document_id=:doc"), dict(doc=pending))
    await management(lab, lab.other, 34)
    await ask(lab, QUESTION, expected.replace("35", "34"), actor=lab.other)
    await ask(lab, "各知识库有多少可检索文档？",
              f"当前可访问 1 个知识库。{NAME} 有 34 份可检索文档。", actor=lab.other)
    await ask(lab, QUESTION, expected)
    assert (await lab.client.get(before)).status_code == 404


async def test_versioned_document_titles_do_not_multiply_or_bypass_inventory(lab):
    lab.app.dependency_overrides[private_assets.storage] = lambda: None
    for module in (document_management, knowledge):
        lab.app.include_router(module.router, prefix="/api/v1")
    doc = lab.documents["2026年11月"]
    async with lab.factory.begin() as db:
        source, markdown = (await db.execute(text("""
            SELECT source_version_id,markdown_id FROM v5_document_markdown_versions WHERE document_id=:doc
        """), dict(doc=doc))).one()
        await db.execute(text("UPDATE v5_documents SET name='原始标题' WHERE document_id=:doc"), dict(doc=doc))
        await db.execute(text("""
            INSERT INTO v5_document_source_versions
            (source_version_id,document_id,processing_doc_id,revision,content_id,filename,extension,mime_type,
             size_bytes,sha256,state,created_by,target_stage)
            SELECT gen_random_uuid(),document_id,processing_doc_id,2,content_id,'非当前文件.pdf',extension,
                   mime_type,size_bytes,sha256,state,created_by,target_stage
              FROM v5_document_source_versions WHERE source_version_id=:src
        """), dict(src=source))
        for title in ("旧生成结果", "本期月报"):
            job = await enqueue_document_ai(db, document_id=doc, source_version_id=source,
                                            actor_id=lab.admin.principal_id, job_id=uuid4(), details={})
            await db.execute(text("UPDATE v5_document_update_jobs SET state='succeeded' WHERE job_id=:job"),
                             dict(job=job))
            await db.execute(text("""
                INSERT INTO v5_document_ai_runs
                    (job_id,document_id,source_version_id,markdown_id,actor_epoch,mode,binding,sent,result,generated_at)
                VALUES (:job,:doc,:src,:md,0,'regenerate','{}',1,
                        jsonb_build_object('title',CAST(:title AS text),'description','资料',
                                           'keywords',jsonb_build_array('销售','收入','成本')),now())
            """), dict(job=job, doc=doc, src=source, md=markdown, title=title))
        await db.execute(text("""
            INSERT INTO v5_document_ai_edits(document_id,markdown_id,fields,revision,edited_by)
            VALUES(:doc,:md,'{"title":"手工月报"}',1,:actor)
        """), dict(doc=doc, md=markdown, actor=lab.admin.principal_id))

    async def page(term, offset=0):
        result = await lab.client.get(f"https://s82/api/v1/v5/kb/{lab.kb}/documents",
                                      params=dict(q=term, limit=1, offset=offset, extension="pdf", confidential=False))
        assert result.status_code == 200, result.text
        return result.json()

    await management(lab, lab.admin, 2)
    question = "每个知识库有多少文档，其中可检索的有多少？"
    expected = "当前可访问 1 个知识库。经营资料（合成） 有 2 份文档，其中 2 份可检索。"
    before = await ask(lab, question, expected)
    terms = ("原始标题", "2026年11月.pdf", "本期月报", "手工月报")
    for term in terms:
        result = await page(term)
        assert result["total"] == 1
        item, = result["items"]
        assert item["document_id"] == str(doc) and item["display_title"] == "手工月报"
    for term in ("旧生成结果", "非当前文件.pdf"):
        assert (await page(term))["total"] == 0
    pages = [await page("月报", offset) for offset in range(3)]
    assert [p["total"] for p in pages] == [2, 2, 2] and not pages[2]["items"]
    assert {p["items"][0]["document_id"] for p in pages[:2]} == set(map(str, lab.documents.values()))
    async with lab.factory.begin() as db:
        await db.execute(text("""
            INSERT INTO resource_grants(grant_id,grantee_id,doc_id,action,effect)
            SELECT gen_random_uuid(),:actor,processing_doc_id,'view','deny' FROM v5_documents WHERE document_id=:doc
        """), dict(actor=lab.admin.principal_id, doc=doc))
    for term in terms:
        assert (await page(term))["total"] == 0
    await management(lab, lab.admin, 1)
    await ask(lab, question, expected.replace("2 份", "1 份"))
    assert (await lab.client.get(before)).status_code == 404


async def test_multi_empty_and_unlinked(lab):
    kb = uuid4()
    async with lab.factory.begin() as db:
        await db.execute(text("""INSERT INTO v5_knowledge_bases(kb_id,owner_id,slug,name,confidential,state,settings)
            VALUES(:kb,:owner,:slug,'乙库',false,'active','{}')"""),
            dict(kb=kb, owner=lab.admin.principal_id, slug=kb.hex))
        await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
            VALUES(gen_random_uuid(),:owner,:kb,'view','allow')"""), dict(owner=lab.admin.principal_id, kb=kb))
    await ask(lab, "知识库“乙库”有多少文档？", "当前匹配 1 个知识库。乙库 有 0 份文档。")
    await ask(lab, "知识库“未授权库”有多少文档？", "当前可见范围内未能唯一匹配该知识库，请核对名称。")
    doc, src = await seed_document(lab.factory, lab.admin.principal_id, lab.kb, kb)
    deleted, _ = await seed_document(lab.factory, lab.admin.principal_id, kb)
    detached, _ = await seed_document(lab.factory, lab.admin.principal_id, kb)
    async with lab.factory.begin() as db:
        await db.execute(text("UPDATE v5_documents SET state='deleted' WHERE document_id=:doc"), dict(doc=deleted))
        await db.execute(text("UPDATE v5_document_kb_links SET state='removing' WHERE document_id=:doc"), dict(doc=detached))
        await db.execute(text("""INSERT INTO v5_document_source_versions
            (source_version_id,document_id,processing_doc_id,revision,content_id,filename,extension,mime_type,
             size_bytes,sha256,state,created_by,target_stage)
            SELECT gen_random_uuid(),document_id,processing_doc_id,2,content_id,filename,extension,mime_type,
             size_bytes,sha256,state,created_by,target_stage FROM v5_document_source_versions WHERE source_version_id=:src
        """), dict(src=src))
    await ask(lab, QUESTION, "当前可访问 2 个知识库。乙库 有 1 份文档。经营资料（合成） 有 3 份文档。")
    await ask(lab, "列出前 1 个知识库和每库文档数",
              "当前可访问 2 个知识库。乙库 有 1 份文档。仅展示前 1 个，其余 1 个未展示。")
    async with lab.factory.begin() as db:
        await db.execute(text("UPDATE resource_grants SET revoked_at=now() WHERE grantee_id=:id"),
                         dict(id=lab.admin.principal_id))
    await ask(lab, QUESTION, "当前没有可见的知识库。")


async def test_content_plus_inventory(lab):
    for mode in ("workflow", "agents"):
        path = await submit(lab, body=dict(question="各知识库有多少文档？并分析" + SINGLE,
                                           overrides=dict(OPTIONS, mode=mode)), case="single")
        run, nodes = await finished(lab, path)
        assert run["result"]["answer"].startswith("当前可访问 1 个知识库。经营资料（合成） 有 2 份文档。")
        assert "120" in run["result"]["answer"] and run["result"]["refs"]
        assert any(n["node_key"] in ("research", "retrieval") and n["status"] == "completed" for n in nodes)


@pytest.mark.parametrize("mode", ["workflow", "agents"])
@pytest.mark.parametrize("cause", ["missing", "fault", "revoke"])
async def test_no_bad_inventory_delivery(lab, monkeypatch, mode, cause):
    from app.services.workflow.tools import Facts
    from app.services.document_access import DocumentAccessService
    from sqlalchemy.exc import SQLAlchemyError

    async def missing(*args):
        return Facts("stats", 1, [{"name": "name_only"}])

    async def fault(*args, **kwargs):
        raise SQLAlchemyError("private_DUMMY")

    deliver = Runtime.deliver

    async def revoke(rt, *args):
        async with lab.factory.begin() as db:
            await db.execute(text("UPDATE v5_documents SET confidential=true WHERE document_id=:doc"),
                             dict(doc=next(iter(lab.documents.values()))))
        await deliver(rt, *args)

    if cause == "missing":
        monkeypatch.setattr(Runtime, "query", missing)
    elif cause == "fault":
        monkeypatch.setattr(DocumentAccessService, "document_inventory", fault)
    else:
        monkeypatch.setattr(Runtime, "deliver", revoke)
    path = await submit(lab, body=dict(question=QUESTION, overrides=dict(OPTIONS, mode=mode)))
    await wait(lab, path)
    if cause == "revoke":
        assert (await lab.client.get(path)).status_code == 404
        async with lab.factory.begin() as db:
            await db.execute(text("UPDATE v5_documents SET confidential=false WHERE document_id=:doc"),
                             dict(doc=next(iter(lab.documents.values()))))
    run = await read(lab, path)
    assert run["status"] == "failed" and not run["result"] and run["usage"]["attempts"] == 0
    assert run["error_code"] == {"missing": "INVENTORY_INCOMPLETE", "fault": "INVENTORY_UNAVAILABLE",
                                 "revoke": "ACCESS_OR_STATE_CHANGED"}[cause]
    assert "DUMMY" not in str(run)


async def test_current_native_publications_without_fixture_plan(store, monkeypatch):
    """Real Native V2, current publication and console planner. No model endpoints or Milvus."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.api.authentication import COOKIE
    from app.services.authentication import authenticate
    from app.services.private_assets import Assets
    from app.services.workflow.inventory import inventory_intent
    from app.services.workflow.tools import query
    from tests.s81_pg_fixture import prepare
    from tests import test_phase5_retrieval_integration as p5

    name = await prepare()
    engines = [create_async_engine(f"postgresql+asyncpg://cdp_v5_{role}@cdp-s81a-pg/{name}")
               for role in ("app", "migrator")]
    app, mig = (async_sessionmaker(e, expire_on_commit=False, autoflush=False) for e in engines)
    adapter = p5.MemoryDense()
    monkeypatch.setenv("CDP_V5_DENSE_DATABASE", adapter.database)
    monkeypatch.setenv("CDP_V5_MAX_OPEN_STAGE", "PUBLISHED")
    blobs = p5.DocumentBlobStore(store.root, minio_client=p5.FakeMinio(), bucket="test-originals",
                                 artifact_bucket="test-artifacts")
    worker = p5.DocumentUpdateCoordinator(mig, store, blobs, adapter=adapter,
                                          embeddings=[p5.mock_embedding(dimension=8, metric="cosine")])
    try:
        await p5.seed_mock_profile(mig)
        _, employee, secret = await p5.ensure_super_admin(app)
        async with p5.phase5_client(app, store, employee, secret, monkeypatch, blobs) as sa:
            ids = [(await p5.create_kb(sa, label, "private", False))["kb_id"] for label in ("甲", "乙")]
            await p5.upload_and_process(sa, worker, mig, "sample.md", "# Input\n\nNative V2 sample.", ids)
            token = sa.cookies.get(COOKIE)
            async with app() as db:
                actor = await authenticate(db, token)
                api = Assets(db, actor, token, store)
                intent = inventory_intent("各知识库有多少文档，其中可检索的有多少？")
                facts = await query(api, intent)
                assert facts.total == 2
                assert {row["name"] for row in facts.items} == {"甲", "乙"}
                assert all(row["document_count"] == row["searchable_document_count"] == 1 for row in facts.items), facts.items
                async with mig.begin() as session:
                    await session.execute(text("UPDATE v5_lexical_projections SET published=false"))
                facts = await query(api, intent)
                assert all(row["document_count"] == 1 and row["searchable_document_count"] == 0
                           for row in facts.items)
                assert not adapter.calls
    finally:
        for engine in engines:
            await engine.dispose()

"""Synthetic documents and test identities. Only run on the throwaway S8.2 PG17 network."""
import os
import secrets
from contextlib import asynccontextmanager
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.services import lexical_index
from app.services.embedding_profile import EmbeddingProfileCatalog, profile_from_compute
from app.services.index_versions import IndexVersionService
from app.services.retrieval_execution import ConsolePlan, ConsoleResource
from tests.s81_pg_fixture import prepare
from tests.test_phase2_knowledge_permissions import seed_document
from tests.test_s7_6_index_versions import _dense_resource, _space


async def _identity(db, role, name):
    principal_id, token = uuid4(), secrets.token_urlsafe(32)
    await db.execute(text("""INSERT INTO principals(principal_id,issuer,subject,kind,status)
        VALUES(:id,'local',:subject,'user','active')"""), dict(id=principal_id, subject=principal_id.hex))
    await db.execute(text("""INSERT INTO user_accounts(user_id,name,role,status)
        VALUES(:id,:name,:role,'ACTIVE')"""), dict(id=principal_id, name=name, role=role))
    await db.execute(text("""INSERT INTO identity_sessions(session_id,user_id,token_digest,epoch,expiry)
        VALUES(gen_random_uuid(),:id,:digest,0,now()+interval '1 hour')"""),
                     dict(id=principal_id, digest=sha256(token.encode()).digest()))
    return SimpleNamespace(principal_id=principal_id, token=token)


DEFAULT_REPORTS = (("2026年10月", 100), ("2026年11月", 120))


async def seed(corpus):
    corpus.kb = uuid4()
    denied = uuid4()
    async with corpus.factory.begin() as db:
        corpus.admin = await _identity(db, "ADMIN", "试验台管理员")
        corpus.other = await _identity(db, "ADMIN", "另一名管理员")
        corpus.user = await _identity(db, "USER", "试验台普通用户")
        corpus.sa = await _identity(db, "SUPER_ADMIN", "试验台系统管理员")
        for kb, name, owner in [(corpus.kb, "经营资料（合成）", corpus.admin), (denied, "未授权库", corpus.other)]:
            await db.execute(text("""INSERT INTO v5_knowledge_bases(kb_id,owner_id,slug,name,confidential,state,settings)
                VALUES(:id,:owner,:slug,:name,false,'active','{}')"""),
                             dict(id=kb, owner=owner.principal_id, slug="s82-" + kb.hex, name=name))
            await db.execute(text("""INSERT INTO resource_grants(grant_id,grantee_id,kb_id,action,effect)
                VALUES(gen_random_uuid(),:owner,:id,'view','allow')"""), dict(id=kb, owner=owner.principal_id))

    resources = []
    corpus.documents = {}
    for period, value in corpus.reports:
        name = f"经营月报 · {period}.pdf"
        doc, source = await seed_document(corpus.factory, corpus.admin.principal_id, corpus.kb, name=name)
        corpus.documents[period] = doc
        async with corpus.factory.begin() as db:
            proc = await db.scalar(text("SELECT processing_doc_id FROM v5_documents WHERE document_id=:doc"), dict(doc=doc))
            await db.execute(text("UPDATE v5_document_kb_links SET retrieval_enabled=true WHERE document_id=:doc"),
                             dict(doc=doc))
        body = (f"{period} 营业收入 {value} 万元。按人民币口径披露。" if value is not None
                else f"{period} 仅披露仓储和物流情况。")
        if isinstance(value, str):
            body = value
        item = await _dense_resource(corpus, kb=corpus.kb, actor=corpus.admin, doc=proc, space=_space(),
                                     text_value=body)
        resources.append(item)
        async with corpus.factory.begin() as db:
            await db.execute(text("""INSERT INTO v5_document_markdown_versions
                (document_id,source_version_id,markdown_id,markdown_kind)
                SELECT :doc,:source,markdown_id,'mineru' FROM v5_chunk_builds WHERE build_id=:build"""),
                             dict(doc=doc, source=source, build=item.build_id))
            await lexical_index.publish(db, proc, item.build_id)
            compute = await db.scalar(text("SELECT snapshot->'compute' FROM v5_runs WHERE doc_id=:proc"), dict(proc=proc))
    profile = profile_from_compute(compute)
    versions = IndexVersionService(corpus.factory)
    version = await versions.create(kb_id=corpus.kb, vector_space=profile.vector_space, request_key="s82")
    await versions.bind(version.index_version_id, [r.object_id for r in resources])
    await versions.validate(version.index_version_id)
    await versions.switch(version.index_version_id, expected_current_version_id=None, expected_generation=None)
    corpus.profiles = EmbeddingProfileCatalog((profile,), profile, "fixture")
    # Newest document would win recency ordering without the normal KB predicate.
    await seed_document(corpus.factory, corpus.other.principal_id, denied, name="经营月报 · 未授权.pdf")


@asynccontextmanager
async def isolated(*, reports=DEFAULT_REPORTS):
    if (os.getenv("CDP_S82_TEST"), os.getenv("CDP_S81_TEST")) != ("cdp-s82-pg", "cdp-s81a-pg"):
        raise RuntimeError("Requires the isolated S8.2 network")
    db = await prepare(use_upgrade=True)
    suffix = "@cdp-s82-pg/" + db
    admin, app = (create_async_engine("postgresql+asyncpg://cdp_v5_" + role + suffix, hide_parameters=True)
                  for role in ("migrator", "app"))
    corpus = SimpleNamespace(database=db, reports=reports, factory=async_sessionmaker(admin, expire_on_commit=False),
                             sessions=async_sessionmaker(app, expire_on_commit=False), engine=app)
    try:
        await seed(corpus)
        yield corpus
    finally:
        await app.dispose()
        await admin.dispose()


async def fixture_plan(self, *, selected_kb_ids, profile, **_):
    """Adapt the S7.6 synthetic Build records to the existing console. Keep ACL and active pointer checks."""
    kbs = await self._authorized_kbs(selected_kb_ids)
    names = {k: v["name"] for k, v in kbs.items()}
    docs = await self._authorized_documents(selected_kb_ids, names)
    resources = []
    for doc in docs:
        rows = (await self.db.execute(text("""
            SELECT r.*,v.generation,v.state,m.markdown_id,m.source_version_id,b.count
            FROM v5_index_version_resources r
            JOIN v5_dense_index_versions v USING(index_version_id)
            JOIN v5_index_current_versions c USING(index_version_id)
            JOIN v5_chunk_builds b USING(build_id,doc_id)
            JOIN v5_document_markdown_versions m USING(markdown_id)
            JOIN v5_artifacts a ON a.artifact_id=r.build_id AND a.state='verified'
            WHERE r.doc_id=:proc AND r.kb_id=ANY(CAST(:ids AS uuid[])) AND v.state='current'
              AND v.vector_space_id=:space AND m.document_id=:doc AND m.source_version_id=:source
        """), dict(proc=doc.processing_doc_id, ids=list(doc.kb_ids), space=profile.key,
                   doc=doc.document_id, source=doc.source_version_id))).mappings()
        for row in rows:
            build = SimpleNamespace(document_id=doc.document_id, source_version_id=row["source_version_id"],
                                    build_id=row["build_id"], markdown_id=row["markdown_id"], chunk_count=row["count"],
                                    is_effective=True, label="隔离样本", strategy_id="fixture", strategy_revision="1")
            artifact = SimpleNamespace(embedding_id=row["embedding_id"], profile=profile)
            resources.append(ConsoleResource(doc, build, artifact, row["index_version_id"], row["generation"],
                                             row["state"], row["stored_object_id"], (row["kb_id"],),
                                             (names[row["kb_id"]],), None))
    return ConsolePlan(False, profile, tuple(selected_kb_ids), names, tuple(docs), tuple(resources), {})

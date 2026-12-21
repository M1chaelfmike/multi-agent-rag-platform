"""Targeted S7.8 unit checks. Database/Milvus coverage is kept in integration scripts."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services.document_bulk_update import _dispatch_key
from app.services.document_deletion import _MILVUS_KEY
from app.services.document_management import (
    _match_embedding, mock_embedding,
)
from app.services.document_storage import (
    DocumentBlobStore, InvalidDocumentUpload,
)
from app.services.milvus_filter import DenseScope
from app.services.published_dense_query import PublishedDenseQuery
from app.services.document_management import REGISTRY
from app.services.multi_implementation_retrieval import (
    MultiImplementationRetrieval, QueryEmbeddingTransport, RetrievalUnavailable,
)
from app.schemas.document_management import MultiRetrievalRequest


def test_0028_migration_is_the_registered_head():
    from app.db import bootstrap_postgres

    head, fingerprints = bootstrap_postgres.schema_contract()
    assert head == "20261220_0045"
    assert fingerprints[head] == "86c984ab14551f41bfd01e7dc0ebc9a23bdc251a7dc5ec30d31ed1d9b1dda58a"
    assert fingerprints["20261220_0044"] == "15b0db5eac62c8d6e16383e3c22629659b7fa3ed3cfd6e4823a40b649cb8b87b"
    assert fingerprints["20261219_0043"] == "c2915ce3531f60c2271480482e1ea113ef68217ecb0cf9021a1675024191b7f5"
    assert fingerprints["20261219_0042"] == "95b95e34faf4fc0227181f250a5a26ad1e6530e09f8af9022cdefb292e70b0d7"
    assert fingerprints["20261218_0041"] == fingerprints["20261218_0040"]
    assert fingerprints["20261218_0039"] == fingerprints["20261218_0038"]
    assert fingerprints["20261218_0041"] == (
        "4d985500b0d17b26fe68a0697d1a838e705f40e295f1ca10a593a07452286082"
    )


def test_document_blob_store_accepts_markdown_without_mineru_and_rejects_other_types():
    async def scenario():
        with TemporaryDirectory() as root:
            store = DocumentBlobStore(Path(root))
            with pytest.raises(InvalidDocumentUpload):
                await store.stage("document.docx", b"not allowed")
            with pytest.raises(InvalidDocumentUpload):
                await store.stage("document.md", b"\xff")
            staged = await store.stage("notes.md", "# 标题\n\n正文".encode())
            assert staged.extension == "md"
            assert staged.mime_type == "text/markdown"
            object_id = uuid4()
            key = store.publish(staged, object_id, 1)
            assert key == f"s78/{object_id.hex}.1"
            assert store.path_for("local", key).read_text(encoding="utf8") == "# 标题\n\n正文"

    import asyncio
    asyncio.run(scenario())


def test_embedding_identity_requires_exact_model_revision_and_space():
    config = mock_embedding(dimension=8)
    model = {
        "provider": config.provider,
        "registry_id": config.identity,
        "model": config.model,
        "revision": config.revision,
    }
    assert _match_embedding(
        config, model, {"metric": config.metric}, config.dimension, config.metric,
    )
    assert not _match_embedding(
        config, {**model, "revision": "another-revision"},
        {"metric": config.metric}, config.dimension, config.metric,
    )
    assert not _match_embedding(
        config, model, {"metric": config.metric}, config.dimension + 1, config.metric,
    )


def test_update_dispatch_key_is_stable_and_configuration_sensitive():
    source = uuid4()
    missing = [{"chunker_id": "recursive", "embedding_identity": "mock:sha256:1"}]
    same = [dict(missing[0])]
    changed = [{"chunker_id": "cdp_native", "embedding_identity": "mock:sha256:1"}]
    assert _dispatch_key(source, missing) == _dispatch_key(source, same)
    assert _dispatch_key(source, missing) != _dispatch_key(source, changed)


def test_milvus_cleanup_key_is_closed_to_v5_dense_databases():
    suffix = "a" * 64
    assert _MILVUS_KEY.fullmatch(f"cdp-dense/1/cdp_v5_dense_v1/g2/d1_{suffix}")
    assert _MILVUS_KEY.fullmatch(f"cdp-dense/1/cdp_v5_test_{'b' * 32}/g9/d1_{suffix}")
    assert not _MILVUS_KEY.fullmatch(f"cdp-dense/1/default/g2/d1_{suffix}")
    assert not _MILVUS_KEY.fullmatch(f"cdp-dense/1/cdp_v5_dense_v1/g0/d1_{suffix}")


def test_shared_binding_matches_requested_kb_but_plan_keeps_physical_anchor_kb():
    physical_kb, binding_kb, doc = uuid4(), uuid4(), uuid4()

    class Resource:
        binding_kb_id = binding_kb
        scope = DenseScope(
            database="cdp_v5_dense_v1",
            collection="d1_" + "a" * 64,
            scope="a" * 64,
            kb_id=physical_kb,
            doc_id=doc,
            markdown_id=uuid4(),
            build_id=uuid4(),
            embedding_id=uuid4(),
            generation=1,
            attempt_id=uuid4(),
            dimension=8,
            metric="cosine",
            chunk_count=1,
            compute_fp="b" * 64,
            manifest_sha="c" * 64,
            space_fp="d" * 64,
        )

    from app.services.milvus_filter import DenseFilter
    assert PublishedDenseQuery._matches(DenseFilter(kb_id=binding_kb), Resource())
    assert not PublishedDenseQuery._matches(DenseFilter(kb_id=physical_kb), Resource())


def test_enabled_chunkers_are_the_existing_registry_entries():
    # Selection is by stable strategy_id and revision, never display name.
    identities = {(item.strategy_id, item.strategy_rev) for item in REGISTRY.list_strategies()}
    assert ("cdp_native", REGISTRY.get("cdp_native").strategy_rev) in identities
    assert ("recursive", REGISTRY.get("recursive").strategy_rev) in identities


def test_retrieval_uses_exactly_one_selected_binding_and_reports_skipped_documents():
    import asyncio

    kb_id, scope_id, canonical_doc, logical_doc = uuid4(), uuid4(), uuid4(), uuid4()
    missing_doc, index_id, build_id, embedding_id, chunk_id = (
        uuid4(), uuid4(), uuid4(), uuid4(), uuid4(),
    )
    config = mock_embedding(dimension=2)
    model = {
        "provider": config.provider, "registry_id": config.identity,
        "model": config.model, "revision": config.revision,
    }

    class Mappings(list):
        def all(self):
            return list(self)

    class Scalars(list):
        def all(self):
            return list(self)

    class Result:
        def __init__(self, rows=None, scalars=None):
            self.rows = rows or []
            self.values = scalars or []

        def mappings(self):
            return Mappings(self.rows)

        def scalars(self):
            return Scalars(self.values)

    class Db:
        bind = None

        async def execute(self, statement, _params=None):
            sql = str(statement)
            if "v5_index_publication_scopes" in sql:
                return Result(rows=[{
                    "scope_id": scope_id, "index_version_id": index_id,
                    "generation": 1, "vector_space": {"metric": "cosine"},
                    "doc_id": canonical_doc, "build_id": build_id,
                    "embedding_id": embedding_id, "model_identity": model,
                    "dimension": 2, "metric": "cosine",
                    "strategy_id": "cdp_native", "logical_document_id": logical_doc, "confidential": False,
                }])
            if "AS snapshot_impl" in sql:
                from app.services.chunking import configuration as cfg
                from app.services.chunking.build_identity import computation_digest
                from app.services.chunking.contracts import COMPACT_REV, COMPACT_STRATEGY_REV
                params = cfg.accept(cfg.defaults())["cdp_native"]["params"]
                return Result(rows=[dict(
                    document_id=logical_doc, processing_doc_id=canonical_doc, source_version_id=uuid4(),
                    build_id=build_id, markdown_id=uuid4(), strategy_id="cdp_native",
                    strategy_rev=COMPACT_STRATEGY_REV, algorithm_version=COMPACT_STRATEGY_REV,
                    implementation_rev=COMPACT_REV, snapshot_impl=COMPACT_REV, build_options=params,
                    params_hash=computation_digest(params), count=1, verified_at=None, markdown_created_at=None,
                )])
            if "SELECT chunk_id,text,seq" in sql:
                return Result(rows=[{"chunk_id": chunk_id, "text": "exact hit", "seq": 0,
                                     "build_id": build_id, "sha": b"s"*32}])
            if "SELECT document_id FROM v5_document_kb_links" in sql:
                return Result(scalars=[logical_doc, missing_doc])
            raise AssertionError(sql)

        async def rollback(self):
            return None

    calls = []

    class Published:
        db = Db()

        async def search(self, selected_scope, selection, vector, top_k):
            calls.append((selected_scope, selection, vector, top_k))
            hit = SimpleNamespace(
                pk=1, distance=0.9,
                metadata={"chunk_id": str(chunk_id), "seq": 0, "chunk_sha": (b"s"*32).hex()},
            )
            return SimpleNamespace(index_version_id=index_id, hits=(hit,))

    class Transport(QueryEmbeddingTransport):
        async def embed(self, selected, query):
            assert selected is config
            assert query == "question"
            return (0.1, 0.2)

    async def scenario():
        service = MultiImplementationRetrieval(
            Published(), Transport(), embeddings=[config],
        )
        result = await service.search(MultiRetrievalRequest(
            kb_id=kb_id, chunker_id="cdp_native",
            embedding_identity=config.identity, query="question", top_k=5,
        ))
        assert len(calls) == 1
        assert calls[0][0] == scope_id
        assert calls[0][1].build_id == build_id
        assert calls[0][1].embedding_id == embedding_id
        assert result.available_documents == 1
        assert result.skipped_documents == [missing_doc]
        assert result.items[0].text == "exact hit"

    asyncio.run(scenario())

import asyncio
from hashlib import sha256
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from app.api import model_dispatch
from app.services.dense_contract import InvalidDense, Target
from app.services.dense_milvus import MilvusDense
from app.services.dense_verify import unpack
from app.services.embedding_contract import Space, computation
from app.services.embedding_foundation import render
from app.services.milvus_filter import (
    DenseFilter, DenseFilterPlan, DenseScope, build_filter_plan, validate_scope_row,
)
from app.services.processing_worker import Claim
from tests.test_s7_4_embeddings import inputs

DATABASE = "cdp_v5_test_" + "a" * 32
PHYSICAL = ("scope", "kb_id", "doc_id", "build_id", "embedding_id", "generation",
            "attempt_id", "compute_fp", "manifest_sha", "space_fp")


def make_target(build, chunks, space, *, embedding_id=None, kb_id=None, namespace=None):
    spec = computation(build, chunks, space)
    raw, manifest_sha = render(spec)
    payload = unpack(spec, raw, manifest_sha)
    run, stage, attempt = uuid4(), uuid4(), uuid4()
    claim = Claim(run, stage, attempt, 1, namespace or f"{run.hex}/{stage.hex}/{attempt.hex}/1")
    return Target(DATABASE, kb_id or uuid4(), embedding_id or uuid4(), 1, claim, payload)


def scope_of(target, markdown_id=None):
    return DenseScope(
        database=target.database, collection=target.collection, scope=target.scope,
        kb_id=target.kb_id, doc_id=UUID(target.identity["doc_id"]),
        markdown_id=markdown_id or uuid4(),
        build_id=UUID(target.identity["build_id"]),
        embedding_id=target.embedding_id, generation=target.generation,
        attempt_id=UUID(target.identity["attempt_id"]),
        dimension=target.payload.dimension, metric=target.payload.spec["options"]["metric"],
        chunk_count=target.payload.count, compute_fp=target.identity["compute_fp"],
        manifest_sha=target.identity["manifest_sha"], space_fp=target.identity["space_fp"],
    )


def test_multi_build_multi_embedding_scopes_and_scoped_primary_keys():
    build, chunks, _ = inputs()
    spaces = (Space(9, 1, 2, "cosine"), Space(13, 1, 2, "cosine"), Space(9, 1, 3, "l2"))
    targets = [make_target(build, chunks, space) for space in spaces]
    assert len({target.scope for target in targets}) == 3
    assert len({target.collection for target in targets}) == 3
    assert {target.payload.dimension for target in targets} == {9, 13}
    assert targets[0].payload.spec["options"]["metric"] == "cosine"
    assert targets[2].payload.spec["options"]["metric"] == "l2"
    assert targets[0].payload.spec["options"]["shard_size"] == 2
    assert targets[2].payload.spec["options"]["shard_size"] == 3
    for target in targets:
        rows = [target.metadata(seq) for seq in range(target.payload.count)]
        assert [row["pk"] for row in rows] == list(range(1, target.payload.count + 1))
        assert all(row["scope"] == target.scope for row in rows)
        assert all(row["build_id"] == target.identity["build_id"] for row in rows)
        assert all(row["embedding_id"] == str(target.embedding_id) for row in rows)

    # seq + 1 is only a collection-scoped key. A new build or attempt reuses the
    # same numeric sequence in a different physical collection.
    other_build, other_chunks, _ = inputs()
    other = make_target(other_build, other_chunks, spaces[0])
    replay = Target(targets[0].database, targets[0].kb_id, targets[0].embedding_id,
                    targets[0].generation, targets[0].claim, targets[0].payload)
    different_attempt = make_target(build, chunks, spaces[0], embedding_id=targets[0].embedding_id)
    assert other.scope != targets[0].scope and other.collection != targets[0].collection
    assert different_attempt.scope != targets[0].scope
    assert replay.scope == targets[0].scope
    assert replay.metadata(0)["pk"] == different_attempt.metadata(0)["pk"] == 1


def test_typed_filter_always_conjoins_complete_server_target():
    build, chunks, _ = inputs()
    target = make_target(build, chunks, Space(9, 1, 2))
    scope = scope_of(target)
    cases = [
        (DenseFilter(kb_id=scope.kb_id), {"kb_id": 2}),
        (DenseFilter(kb_id=scope.kb_id, doc_id=scope.doc_id), {"kb_id": 2, "doc_id": 2}),
        (DenseFilter(doc_id=scope.doc_id, build_id=scope.build_id),
         {"doc_id": 2, "build_id": 2}),
        (DenseFilter(build_id=scope.build_id, embedding_id=scope.embedding_id),
         {"build_id": 2, "embedding_id": 2}),
        (DenseFilter(kb_id=scope.kb_id, doc_id=scope.doc_id, build_id=scope.build_id,
                     embedding_id=scope.embedding_id, generation=scope.generation,
                     scope=scope.scope),
         {"kb_id": 2, "doc_id": 2, "build_id": 2, "embedding_id": 2,
          "generation": 2, "scope": 2}),
    ]
    for selection, duplicated in cases:
        plan = build_filter_plan(scope, selection)
        expression = plan.expression
        for field in PHYSICAL:
            value = target.identity[field] if field in ("kb_id", "doc_id", "build_id",
                                                         "embedding_id", "generation",
                                                         "attempt_id", "compute_fp",
                                                         "manifest_sha", "space_fp") else target.scope
            needle = f"({field} == {value!r})" if isinstance(value, int) else f'({field} == "{value}")'
            assert needle in expression
        for field, count in duplicated.items():
            assert expression.count(f"({field} ==") == count

    # markdown_id is derived through PostgreSQL build lineage, never inserted as
    # an unverified Milvus field or as an invented index_id.
    derived = build_filter_plan(scope, DenseFilter(markdown_id=scope.markdown_id))
    assert "markdown_id" not in derived.expression
    assert "index_id" not in derived.expression

    with pytest.raises(InvalidDense):
        build_filter_plan(scope, DenseFilter(kb_id=uuid4()))
    with pytest.raises(InvalidDense):
        build_filter_plan(scope, DenseFilter(scope="0" * 64))


def test_raw_expression_and_unissued_plans_are_rejected():
    with pytest.raises(TypeError):
        DenseFilter(expression='kb_id == "attacker"')
    with pytest.raises(InvalidDense):
        DenseFilter(scope="not-a-scope")

    build, chunks, _ = inputs()
    target = make_target(build, chunks, Space(9, 1, 2))
    scope = scope_of(target)
    with pytest.raises(InvalidDense):
        DenseFilterPlan(scope, DenseFilter(), 'kb_id == "attacker"')
    adapter = object.__new__(MilvusDense)
    with pytest.raises(InvalidDense):
        list(adapter.filtered_rows('kb_id == "attacker"'))
    with pytest.raises(InvalidDense):
        adapter.filtered_search('kb_id == "attacker"', [0.0] * 9, 1)


def test_scope_row_validation_rejects_foreign_build_scope_or_pk():
    build, chunks, _ = inputs()
    target = make_target(build, chunks, Space(9, 1, 2))
    scope = scope_of(target)
    row = target.metadata(0)
    assert validate_scope_row(scope, row) == row
    for changes in (
        {"scope": "0" * 64}, {"build_id": str(uuid4())}, {"embedding_id": str(uuid4())},
        {"pk": 2, "seq": 0}, {"pk": 1, "seq": 1}, {"chunk_sha": "not-a-sha256"},
    ):
        with pytest.raises(InvalidDense):
            validate_scope_row(scope, dict(row, **changes))


def test_legacy_p5_search_fails_closed_in_managed_v5(monkeypatch):
    monkeypatch.setattr(model_dispatch, "bootstrap_store",
                        lambda: SimpleNamespace(managed=True))
    with pytest.raises(HTTPException) as caught:
        asyncio.run(model_dispatch.search(uuid4(), None, SimpleNamespace(headers={}), None))
    assert caught.value.status_code == 403
    assert caught.value.detail == "V5_AUTHORIZED_SEARCH_REQUIRED"
    from app.api import processing_runs
    monkeypatch.setattr(processing_runs, "bootstrap_store",
                        lambda: SimpleNamespace(managed=True))
    with pytest.raises(HTTPException) as legacy:
        processing_runs.require_legacy_v4_read_allowed()
    assert legacy.value.status_code == 403
    assert legacy.value.detail == "V5_AUTHORIZED_READ_REQUIRED"

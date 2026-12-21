"""PostgreSQL transactions for immutable Dense IndexVersion snapshots."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import text

from app.repositories import dense_resources
from app.services.dense_contract import target_identity, target_scope
from app.services.index_version_contract import (
    IncompatibleVectorSpace,
    IndexVersionConflict,
    InvalidIndexVersion,
    UnregisteredDenseResource,
    UnsealedDenseResource,
    VectorSpaceIdentity,
)
from app.services.milvus_filter import DenseScope


@dataclass(frozen=True)
class PublicationScope:
    scope_id: UUID
    kb_id: UUID
    vector_space: VectorSpaceIdentity
    next_generation: int


@dataclass(frozen=True)
class IndexVersionRecord:
    index_version_id: UUID
    scope_id: UUID
    kb_id: UUID
    generation: int
    request_key: str
    request_digest: bytes
    vector_space: VectorSpaceIdentity
    state: str
    validated_at: Any
    activated_at: Any


@dataclass(frozen=True)
class DenseResourceSnapshot:
    stored_object_id: UUID
    attempt_id: UUID
    kb_id: UUID
    doc_id: UUID
    build_id: UUID
    embedding_id: UUID
    dense_generation: int
    dense_scope: str
    vector_space: VectorSpaceIdentity
    object_key: str
    object_version: str
    checksum: bytes
    state: str
    rev: int
    size: int


@dataclass(frozen=True)
class CurrentIndex:
    scope_id: UUID
    index_version_id: UUID
    generation: int
    rev: int


@dataclass(frozen=True)
class IndexVersionResource:
    stored_object_id: UUID
    attempt_id: UUID
    kb_id: UUID
    doc_id: UUID
    build_id: UUID
    embedding_id: UUID
    dense_generation: int
    dense_scope: str
    object_key: str
    object_version: str
    checksum: bytes
    vector_space: VectorSpaceIdentity


@dataclass(frozen=True)
class QueryIndexResource:
    stored_object_id: UUID
    scope: DenseScope
    binding_kb_id: UUID | None = None


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _vector_from_values(model, options) -> VectorSpaceIdentity:
    return VectorSpaceIdentity.from_persisted(model, options)


def _scope_from_row(row) -> PublicationScope:
    vector = _vector_from_values(row["model_identity"], row["vector_space"])
    if (vector.identity != row["vector_space_id"]
            or vector.binding_rev != row["binding_rev"]
            or vector.dimension != row["dimension"]
            or vector.metric != row["metric"]
            or vector.target_space != row["target_space"]):
        raise IncompatibleVectorSpace("persisted publication scope identity is inconsistent")
    return PublicationScope(
        row["scope_id"], row["kb_id"], vector, row["next_generation"],
    )


def _version_from_row(row) -> IndexVersionRecord:
    vector = _vector_from_values(row["model_identity"], row["vector_space"])
    if (vector.identity != row["vector_space_id"]
            or vector.binding_rev != row["binding_rev"]
            or vector.dimension != row["dimension"]
            or vector.metric != row["metric"]
            or vector.target_space != row["target_space"]):
        raise IncompatibleVectorSpace("persisted IndexVersion identity is inconsistent")
    return IndexVersionRecord(
        index_version_id=row["index_version_id"],
        scope_id=row["scope_id"],
        kb_id=row["kb_id"],
        generation=row["generation"],
        request_key=row["request_key"],
        request_digest=bytes(row["request_digest"]),
        vector_space=vector,
        state=row["state"],
        validated_at=row["validated_at"],
        activated_at=row["activated_at"],
    )


def _resource_from_row(row) -> IndexVersionResource:
    vector = _vector_from_values(row["model_identity"], row["vector_space"])
    if (vector.identity != row["vector_space_id"]
            or vector.binding_rev != row["binding_rev"]
            or vector.dimension != row["dimension"]
            or vector.metric != row["metric"]
            or vector.target_space != row["target_space"]):
        raise IncompatibleVectorSpace("persisted resource identity is inconsistent")
    return IndexVersionResource(
        stored_object_id=row["stored_object_id"],
        attempt_id=row["attempt_id"],
        kb_id=row["kb_id"],
        doc_id=row["doc_id"],
        build_id=row["build_id"],
        embedding_id=row["embedding_id"],
        dense_generation=row["dense_generation"],
        dense_scope=row["dense_scope"],
        object_key=row["object_key"],
        object_version=row["object_version"],
        checksum=bytes(row["checksum"]),
        vector_space=vector,
    )


async def ensure_scope(db, kb_id: UUID, vector: VectorSpaceIdentity) -> PublicationScope:
    """Create or replay the stable KB + complete-vector-space scope."""
    if not isinstance(vector, VectorSpaceIdentity):
        raise IncompatibleVectorSpace("complete vector-space identity is required")
    if not await db.scalar(text("""SELECT EXISTS (
        SELECT 1 FROM v5_knowledge_bases WHERE kb_id=:kb AND state='active')
    """), {"kb": kb_id}):
        raise InvalidIndexVersion("publication scope KB is unavailable")
    inserted = await db.scalar(text("""
        INSERT INTO v5_index_publication_scopes(
            scope_id,kb_id,model_identity,vector_space,vector_space_id,
            binding_rev,dimension,metric,target_space,next_generation
        ) VALUES(
            :scope_id,:kb_id,CAST(:model AS jsonb),CAST(:options AS jsonb),:space_id,
            :binding_rev,:dimension,:metric,:target_space,1
        )
        ON CONFLICT (kb_id,vector_space_id) DO NOTHING
        RETURNING scope_id
    """), {
        "scope_id": uuid4(),
        "kb_id": kb_id,
        "model": _json(vector.model),
        "options": _json(vector.options),
        "space_id": vector.identity,
        "binding_rev": vector.binding_rev,
        "dimension": vector.dimension,
        "metric": vector.metric,
        "target_space": vector.target_space,
    })
    row = (await db.execute(text("""
        SELECT * FROM v5_index_publication_scopes
         WHERE kb_id=:kb AND vector_space_id=:space_id
         FOR UPDATE
    """), {"kb": kb_id, "space_id": vector.identity})).mappings().one()
    scope = _scope_from_row(row)
    if not scope.vector_space.compatible_with(vector):
        raise IncompatibleVectorSpace("vector-space identity conflicts with the publication scope")
    return scope


async def get_scope(db, scope_id: UUID, *, lock=False) -> PublicationScope | None:
    suffix = " FOR UPDATE" if lock else ""
    row = (await db.execute(text(
        "SELECT * FROM v5_index_publication_scopes WHERE scope_id=:scope" + suffix
    ), {"scope": scope_id})).mappings().one_or_none()
    return _scope_from_row(row) if row is not None else None


async def version_by_request(db, scope_id: UUID, request_key: str) -> IndexVersionRecord | None:
    row = (await db.execute(text("""
        SELECT * FROM v5_dense_index_versions
         WHERE scope_id=:scope AND request_key=:key
    """), {"scope": scope_id, "key": request_key})).mappings().one_or_none()
    return _version_from_row(row) if row is not None else None


async def get_version(db, version_id: UUID, *, lock=False) -> IndexVersionRecord | None:
    suffix = " FOR UPDATE" if lock else ""
    row = (await db.execute(text(
        "SELECT * FROM v5_dense_index_versions "
        " WHERE index_version_id=:version" + suffix
    ), {"version": version_id})).mappings().one_or_none()
    return _version_from_row(row) if row is not None else None


async def allocate_generation(db, scope_id: UUID) -> int:
    """Consume a generation atomically; the caller commits it independently."""
    value = await db.scalar(text("""
        UPDATE v5_index_publication_scopes
           SET next_generation=next_generation+1
         WHERE scope_id=:scope
        RETURNING next_generation-1
    """), {"scope": scope_id})
    if value is None:
        raise InvalidIndexVersion("publication scope is unavailable")
    return value


async def insert_version(db, scope: PublicationScope, generation: int,
                         request_key: str, request_digest: bytes) -> IndexVersionRecord | None:
    vector = scope.vector_space
    row = (await db.execute(text("""
        INSERT INTO v5_dense_index_versions(
            index_version_id,scope_id,kb_id,generation,request_key,request_digest,
            model_identity,vector_space,vector_space_id,binding_rev,dimension,metric,
            target_space,state
        ) VALUES(
            :index_version_id,:scope_id,:kb_id,:generation,:request_key,:request_digest,
            CAST(:model AS jsonb),CAST(:options AS jsonb),:space_id,:binding_rev,
            :dimension,:metric,:target_space,'building'
        )
        ON CONFLICT (scope_id,request_key) DO NOTHING
        RETURNING *
    """), {
        "index_version_id": uuid4(),
        "scope_id": scope.scope_id,
        "kb_id": scope.kb_id,
        "generation": generation,
        "request_key": request_key,
        "request_digest": request_digest,
        "model": _json(vector.model),
        "options": _json(vector.options),
        "space_id": vector.identity,
        "binding_rev": vector.binding_rev,
        "dimension": vector.dimension,
        "metric": vector.metric,
        "target_space": vector.target_space,
    })).mappings().one_or_none()
    return _version_from_row(row) if row is not None else None


def _require_context(context) -> None:
    snapshot = context.snapshot
    if not isinstance(snapshot, dict):
        raise UnregisteredDenseResource("verified Dense Attempt snapshot is unavailable")
    authority = snapshot.get("authority")
    compute = snapshot.get("compute")
    source = compute.get("source") if isinstance(compute, dict) else None
    if (not isinstance(authority, dict) or not isinstance(source, dict)
            or context.attempt_state != "succeeded"
            or context.publication_digest is None
            or len(bytes(context.publication_digest)) != 32
            or context.attempt_worker_id != context.run_service_id
            or context.stage_step != "embedding_index"
            or context.stage_state != "succeeded"
            or context.winner_id != context.attempt_id
            or context.run_state != "succeeded"
            or context.run_target != 4
            or context.run_generation <= 0
            or context.run_doc_id != context.embedding_doc_id
            or context.run_doc_id != context.build_doc_id
            or source.get("doc_id") != str(context.run_doc_id)
            or source.get("chunk_build_id") != str(context.build_id)
            or snapshot.get("kind") != "cdp-dense/1"
            or snapshot.get("embedding_id") != str(context.embedding_id)
            or source.get("total_chunk_count") != context.chunk_count):
        raise UnregisteredDenseResource("Dense Attempt lineage is not a verified winner")
    try:
        vector = VectorSpaceIdentity.from_compute(compute)
    except IncompatibleVectorSpace as exc:
        raise UnregisteredDenseResource(str(exc)) from None
    if (context.embedding_dim != vector.dimension
            or context.model_rev != vector.model["revision"]
            or snapshot.get("manifest_sha") != bytes(context.embedding_manifest_sha).hex()):
        raise IncompatibleVectorSpace("embedding metadata conflicts with vector-space identity")


async def load_dense_resource(db, object_id: UUID, *, expected_kb: UUID | None = None,
                              lock: bool = True) -> DenseResourceSnapshot:
    """Load and prove a live registered Dense StoredObject from its lineage."""
    initial = (await db.execute(text("""
        SELECT object_id,backend,attempt_id FROM stored_objects WHERE object_id=:object
    """), {"object": object_id})).mappings().one_or_none()
    if (initial is None or initial["backend"] != "milvus"
            or initial["attempt_id"] is None):
        raise UnregisteredDenseResource("Dense StoredObject is not registered")

    # Match S7.5 lock order: Attempt first, then the registered object.
    context = await dense_resources.load_attempt_context(
        db, initial["attempt_id"], lock=lock,
    )
    _require_context(context)
    suffix = " FOR UPDATE" if lock else ""
    obj = (await db.execute(text(
        "SELECT * FROM stored_objects WHERE object_id=:object" + suffix
    ), {"object": object_id})).mappings().one_or_none()
    if (obj is None or obj["backend"] != "milvus"
            or obj["attempt_id"] != context.attempt_id):
        raise UnregisteredDenseResource("Dense StoredObject registration changed")
    if obj["state"] != "live":
        raise UnsealedDenseResource("Dense StoredObject is not sealed")
    if (len(bytes(obj["checksum"])) != 32 or obj["size"] <= 0
            or not isinstance(obj["object_version"], str)
            or not obj["object_version"].isdigit()
            or int(obj["object_version"]) <= 0):
        raise UnregisteredDenseResource("Dense StoredObject evidence is incomplete")

    snapshot = context.snapshot
    compute = snapshot["compute"]
    vector = VectorSpaceIdentity.from_compute(compute)
    kb_id = UUID(snapshot["authority"]["kb_id"])
    if expected_kb is not None and kb_id != expected_kb:
        raise IncompatibleVectorSpace("Dense resource belongs to another KB")
    manifest = bytes.fromhex(snapshot["manifest_sha"])
    identity = target_identity(
        kb_id=kb_id,
        embedding_id=context.embedding_id,
        generation=context.run_generation,
        attempt_id=context.attempt_id,
        spec=compute,
        manifest_sha=manifest,
    )
    dense_scope = target_scope(snapshot["database"], identity, context.namespace)
    expected_key = (
        f"cdp-dense/1/{snapshot['database']}/g{context.run_generation}/"
        f"d1_{dense_scope}"
    )
    if obj["object_key"] != expected_key:
        raise UnregisteredDenseResource("Dense StoredObject locator conflicts with its lineage")

    owned = await db.scalar(text("""
        SELECT EXISTS (
            SELECT 1
              FROM kb_documents d
              JOIN v5_embeddings e ON e.doc_id=d.kb_document_id
              JOIN v5_chunk_builds b ON b.doc_id=e.doc_id AND b.build_id=e.build_id
             WHERE d.kb_id=:kb AND d.kb_document_id=:doc
               AND d.state='active' AND e.embedding_id=:embedding
               AND e.build_id=:build AND b.doc_id=:doc
        )
    """), {
        "kb": kb_id,
        "doc": context.run_doc_id,
        "embedding": context.embedding_id,
        "build": context.build_id,
    })
    if not owned:
        raise IncompatibleVectorSpace("Dense resource is outside its registered KB document")

    return DenseResourceSnapshot(
        stored_object_id=obj["object_id"],
        attempt_id=context.attempt_id,
        kb_id=kb_id,
        doc_id=context.run_doc_id,
        build_id=context.build_id,
        embedding_id=context.embedding_id,
        dense_generation=context.run_generation,
        dense_scope=dense_scope,
        vector_space=vector,
        object_key=obj["object_key"],
        object_version=obj["object_version"],
        checksum=bytes(obj["checksum"]),
        state=obj["state"],
        rev=obj["rev"],
        size=obj["size"],
    )


def _same_binding(resource: DenseResourceSnapshot, saved: IndexVersionResource) -> bool:
    return (
        resource.stored_object_id == saved.stored_object_id
        and resource.attempt_id == saved.attempt_id
        and resource.kb_id == saved.kb_id
        and resource.doc_id == saved.doc_id
        and resource.build_id == saved.build_id
        and resource.embedding_id == saved.embedding_id
        and resource.dense_generation == saved.dense_generation
        and resource.dense_scope == saved.dense_scope
        and resource.vector_space.compatible_with(saved.vector_space)
        and resource.object_key == saved.object_key
        and resource.object_version == saved.object_version
        and resource.checksum == saved.checksum
    )


async def resources_for_version(db, version_id: UUID) -> tuple[IndexVersionResource, ...]:
    rows = (await db.execute(text("""
        SELECT * FROM v5_index_version_resources
         WHERE index_version_id=:version
         ORDER BY stored_object_id
    """), {"version": version_id})).mappings().all()
    return tuple(_resource_from_row(row) for row in rows)


async def bind_resource(db, version: IndexVersionRecord,
                        object_id: UUID) -> IndexVersionResource:
    if version.state != "building":
        raise IndexVersionConflict("validated IndexVersion resources are immutable")
    existing = (await db.execute(text("""
        SELECT * FROM v5_index_version_resources
         WHERE index_version_id=:version AND stored_object_id=:object
    """), {"version": version.index_version_id, "object": object_id})).mappings().one_or_none()
    try:
        resource = await load_dense_resource(db, object_id, expected_kb=version.kb_id)
    except IncompatibleVectorSpace:
        physical = await load_dense_resource(db, object_id, expected_kb=None)
        linked = await db.scalar(text("""
            SELECT EXISTS(
              SELECT 1 FROM v5_documents d
                JOIN v5_document_kb_links l ON l.document_id=d.document_id
               WHERE d.processing_doc_id=:doc AND d.state='active'
                 AND l.kb_id=:kb AND l.state='active'
            )
        """), {"doc": physical.doc_id, "kb": version.kb_id})
        if not linked:
            raise IncompatibleVectorSpace(
                "Dense resource belongs to an unlinked document KB"
            ) from None
        # The immutable physical identity keeps the anchor KB. The snapshot row
        # carries the KB that logically references the shared object.
        resource = IndexVersionResource(
            stored_object_id=physical.stored_object_id,
            attempt_id=physical.attempt_id,
            kb_id=version.kb_id,
            doc_id=physical.doc_id,
            build_id=physical.build_id,
            embedding_id=physical.embedding_id,
            dense_generation=physical.dense_generation,
            dense_scope=physical.dense_scope,
            object_key=physical.object_key,
            object_version=physical.object_version,
            checksum=physical.checksum,
            vector_space=physical.vector_space,
        )
    if not version.vector_space.compatible_with(resource.vector_space):
        raise IncompatibleVectorSpace(
            "Model, revision, vector space, binding revision, dimension, metric or "
            "target space is incompatible with this IndexVersion",
        )
    if existing is not None:
        saved = _resource_from_row(existing)
        if not _same_binding(resource, saved):
            raise IndexVersionConflict("existing immutable resource binding conflicts")
        return saved

    collision = await db.scalar(text("""
        SELECT stored_object_id FROM v5_index_version_resources
         WHERE index_version_id=:version AND dense_scope=:scope
    """), {"version": version.index_version_id, "scope": resource.dense_scope})
    if collision is not None:
        raise IndexVersionConflict("physical Dense scope is already bound through another object")

    vector = resource.vector_space
    row = (await db.execute(text("""
        INSERT INTO v5_index_version_resources(
            index_version_id,stored_object_id,attempt_id,kb_id,doc_id,build_id,
            embedding_id,dense_generation,dense_scope,model_identity,vector_space,
            vector_space_id,binding_rev,dimension,metric,target_space,object_key,
            object_version,checksum
        ) VALUES(
            :version,:object,:attempt,:kb,:doc,:build,:embedding,:dense_generation,
            :dense_scope,CAST(:model AS jsonb),CAST(:options AS jsonb),:space_id,
            :binding_rev,:dimension,:metric,:target_space,:object_key,:object_version,
            :checksum
        ) RETURNING *
    """), {
        "version": version.index_version_id,
        "object": resource.stored_object_id,
        "attempt": resource.attempt_id,
        "kb": resource.kb_id,
        "doc": resource.doc_id,
        "build": resource.build_id,
        "embedding": resource.embedding_id,
        "dense_generation": resource.dense_generation,
        "dense_scope": resource.dense_scope,
        "model": _json(vector.model),
        "options": _json(vector.options),
        "space_id": vector.identity,
        "binding_rev": vector.binding_rev,
        "dimension": vector.dimension,
        "metric": vector.metric,
        "target_space": vector.target_space,
        "object_key": resource.object_key,
        "object_version": resource.object_version,
        "checksum": resource.checksum,
    })).mappings().one()
    return _resource_from_row(row)


def _verify_native_projection(row, builds):
    """Check the published lexical digest against the ordered Dense input identity."""
    from hashlib import sha256
    from app.services import retrieval_text
    from app.services.chunking.contracts import COMPACT_REV, COMPACT_STRATEGY_REV

    source = row["source"] or {}
    version = retrieval_text.BUDGET
    ordered = source.get("ordered_chunk_identity") if isinstance(source, dict) else None
    if (row["implementation_rev"] != COMPACT_REV or row["strategy_rev"] != COMPACT_STRATEGY_REV
            or builds != {row["build_id"]} or not isinstance(ordered, list)
            or source.get("doc_id") != str(row["doc_id"])
            or source.get("chunk_build_id") != str(row["build_id"])
            or source.get("projection") != dict(version=version, parameters=retrieval_text.parameters(version))
            or not (0 < row["count"] == row["chunk_count"] == row["term_count"]
                    == source.get("total_chunk_count") == len(ordered))):
        raise InvalidIndexVersion("Native V2 requires one build and complete matching projections")
    digest = sha256()
    try:
        for seq, item in enumerate(ordered):
            body = bytes.fromhex(item["sha256"])
            value = bytes.fromhex(item["input_sha256"])
            if item["seq"] != seq or len(body) != 32 or len(value) != 32:
                raise ValueError
            digest.update(UUID(item["chunk_id"]).bytes + body + value)
    except (AttributeError, KeyError, TypeError, ValueError):
        raise InvalidIndexVersion("invalid Native V2 ordered identity") from None
    if row["digest"] != digest.digest():
        raise InvalidIndexVersion("Native V2 lexical and Dense inputs differ")


async def _check_native_projections(db, version_id, saved):
    from app.services import lexical_index, retrieval_text
    from app.services.chunking.contracts import COMPACT_REV, COMPACT_STRATEGY_REV

    # Only the promoted revision has this publication requirement. Keep old
    # snapshots readable. Lock the published row until ready/switch commits.
    rows = (await db.execute(text("""
        SELECT r.doc_id,r.build_id,b.strategy_rev,b.count,ba.implementation_rev,
               ea.snapshot->'compute'->'source' AS source,p.digest,p.chunk_count,
               (SELECT count(*) FROM v5_lexical_terms t
                 WHERE t.projection_id=p.projection_id AND t.build_id=b.build_id) AS term_count
          FROM v5_index_version_resources r
          JOIN v5_chunk_builds b USING (doc_id,build_id)
          JOIN v5_artifacts ba ON ba.artifact_id=r.build_id AND ba.doc_id=r.doc_id
          LEFT JOIN v5_artifacts ea ON ea.artifact_id=r.embedding_id AND ea.doc_id=r.doc_id
          LEFT JOIN LATERAL (
              SELECT projection_id,digest,chunk_count FROM v5_lexical_projections
               WHERE build_id=r.build_id AND doc_id=r.doc_id AND published
                 AND analyzer=:analyzer AND projection=:projection FOR SHARE
          ) p ON true
         WHERE r.index_version_id=:version
           AND (ba.implementation_rev=:impl OR b.strategy_rev=:revision)
    """), dict(version=version_id, impl=COMPACT_REV, revision=COMPACT_STRATEGY_REV,
               analyzer=lexical_index.ANALYZER, projection=retrieval_text.BUDGET))).mappings().all()
    builds = {}
    for resource in saved:
        builds.setdefault(resource.doc_id, set()).add(resource.build_id)
    for row in rows:
        _verify_native_projection(row, builds[row["doc_id"]])


async def revalidate_resources(db, version: IndexVersionRecord, *,
                               lock: bool = True) -> tuple[DenseResourceSnapshot, ...]:
    saved = await resources_for_version(db, version.index_version_id)
    if not saved:
        raise InvalidIndexVersion("an IndexVersion must bind at least one Dense resource")
    resources = []
    for binding in saved:
        current = await load_dense_resource(
            db, binding.stored_object_id, expected_kb=None, lock=lock,
        )
        comparison = current
        if current.kb_id != binding.kb_id:
            linked = await db.scalar(text("""
                SELECT EXISTS(
                  SELECT 1 FROM v5_documents d
                    JOIN v5_document_kb_links l ON l.document_id=d.document_id
                   WHERE d.processing_doc_id=:doc AND d.state='active'
                     AND l.kb_id=:kb AND l.state='active'
                )
            """), {"doc": current.doc_id, "kb": binding.kb_id})
            if not linked:
                raise InvalidIndexVersion("shared Dense binding lost its KB link")
            comparison = IndexVersionResource(
                stored_object_id=current.stored_object_id,
                attempt_id=current.attempt_id,
                kb_id=binding.kb_id,
                doc_id=current.doc_id,
                build_id=current.build_id,
                embedding_id=current.embedding_id,
                dense_generation=current.dense_generation,
                dense_scope=current.dense_scope,
                object_key=current.object_key,
                object_version=current.object_version,
                checksum=current.checksum,
                vector_space=current.vector_space,
            )
        if not _same_binding(comparison, binding):
            raise InvalidIndexVersion("Dense resource changed after snapshot binding")
        if not version.vector_space.compatible_with(comparison.vector_space):
            raise IncompatibleVectorSpace("bound Dense resources use incompatible vector spaces")
        resources.append(comparison)
    await _check_native_projections(db, version.index_version_id, saved)
    return tuple(resources)


def _build_markdown_id(snapshot) -> UUID:
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("compute"), dict):
        raise InvalidIndexVersion("build artifact snapshot is unavailable")
    parents = snapshot["compute"].get("parents")
    matches = [
        parent for parent in parents
        if isinstance(parent, list) and len(parent) == 3 and parent[0] == "markdown"
    ] if isinstance(parents, list) else []
    if len(matches) != 1:
        raise InvalidIndexVersion("build artifact does not identify one markdown parent")
    try:
        markdown_id = UUID(matches[0][1])
    except (TypeError, ValueError):
        raise InvalidIndexVersion("build artifact markdown identity is invalid") from None
    if str(markdown_id) != matches[0][1]:
        raise InvalidIndexVersion("build artifact markdown identity is not canonical")
    return markdown_id


async def resolve_query_resources(
    db, version: IndexVersionRecord, *,
    lock: bool = False,
    allow_historical: bool = False,
) -> tuple[QueryIndexResource, ...]:
    """Resolve immutable physical targets from a validated IndexVersion.

    Normal published retrieval passes the default ``allow_historical=False``.
    Single-document experiments may explicitly open a historical, formerly
    validated IndexVersion; its immutable resources are still re-proved against
    live StoredObjects and the current Document ACL is checked by the caller.
    """
    allowed_states = (
        ("ready", "current", "historical")
        if allow_historical else ("ready", "current")
    )
    if version.state not in allowed_states:
        raise InvalidIndexVersion("IndexVersion is not ready for query resolution")
    suffix = " FOR SHARE OF r" if lock else ""
    rows = (await db.execute(text("""
        SELECT r.*,
               so.backend AS object_backend,
               so.object_key AS object_current_key,
               so.object_version AS object_current_version,
               so.checksum AS object_current_checksum,
               so.attempt_id AS object_current_attempt,
               so.state AS object_state,
               a.namespace,a.state AS attempt_state,a.publication_digest,
               a.worker_id AS attempt_worker_id,a.run_id,a.stage_id,
               run.doc_id AS run_doc_id,
               run.publish_generation,run.run_state,run.target,
               run.service_id,run.snapshot AS run_snapshot,
               s.step AS stage_step,s.state AS stage_state,s.winner_id,
               ba.snapshot AS build_snapshot
          FROM v5_index_version_resources r
          JOIN stored_objects so ON so.object_id=r.stored_object_id
          JOIN v5_attempts a ON a.attempt_id=r.attempt_id
          JOIN v5_runs run ON run.run_id=a.run_id
          JOIN v5_stages s ON s.run_id=a.run_id AND s.stage_id=a.stage_id
          JOIN v5_artifacts ba ON ba.doc_id=r.doc_id
               AND ba.artifact_id=r.build_id AND ba.kind='build'
               AND ba.state='verified'
         WHERE r.index_version_id=:version
         ORDER BY r.stored_object_id
    """ + suffix), {"version": version.index_version_id})).mappings().all()
    if not rows:
        raise InvalidIndexVersion("an IndexVersion must bind at least one Dense resource")

    resolved = []
    for row in rows:
        binding = _resource_from_row(row)
        if (binding.kb_id != version.kb_id
                or not version.vector_space.compatible_with(binding.vector_space)):
            raise IncompatibleVectorSpace("bound Dense resources use incompatible vector spaces")
        if (row["object_state"] != "live" or row["object_backend"] != "milvus"):
            raise UnsealedDenseResource("Dense StoredObject is not sealed")
        if (row["object_current_attempt"] != binding.attempt_id
                or row["object_current_key"] != binding.object_key
                or row["object_current_version"] != binding.object_version
                or bytes(row["object_current_checksum"]) != binding.checksum):
            raise InvalidIndexVersion("Dense StoredObject changed after snapshot binding")
        if (row["attempt_state"] != "succeeded"
                or row["publication_digest"] is None
                or len(bytes(row["publication_digest"])) != 32
                or row["attempt_worker_id"] != row["service_id"]
                or row["stage_step"] != "embedding_index"
                or row["stage_state"] != "succeeded"
                or row["winner_id"] != binding.attempt_id
                or row["run_state"] != "succeeded"
                or row["target"] != 4
                or row["run_doc_id"] != binding.doc_id
                or row["publish_generation"] != binding.dense_generation):
            raise InvalidIndexVersion("Dense Attempt does not match the frozen index snapshot")
        if not isinstance(row["namespace"], str):
            raise InvalidIndexVersion("Dense Attempt namespace is unavailable")

        snapshot = row["run_snapshot"]
        if not isinstance(snapshot, dict):
            raise InvalidIndexVersion("Dense run snapshot is unavailable")
        compute = snapshot.get("compute")
        authority = snapshot.get("authority")
        source = compute.get("source") if isinstance(compute, dict) else None
        manifest_text = snapshot.get("manifest_sha")
        if (snapshot.get("kind") != "cdp-dense/1"
                or not isinstance(compute, dict)
                or source is None
                or not isinstance(authority, dict)
                or not isinstance(manifest_text, str)
                or len(manifest_text) != 64):
            raise InvalidIndexVersion("Dense run identity snapshot is incomplete")
        try:
            manifest_sha = bytes.fromhex(manifest_text)
            if manifest_sha.hex() != manifest_text:
                raise ValueError
        except ValueError:
            raise InvalidIndexVersion("Dense manifest digest is invalid") from None
        vector = VectorSpaceIdentity.from_compute(compute)
        physical_kb = authority.get("kb_id") if isinstance(authority, dict) else None
        try:
            physical_kb_id = UUID(physical_kb)
        except (TypeError, ValueError):
            raise InvalidIndexVersion("Dense authority KB is invalid") from None
        if binding.kb_id != physical_kb_id:
            linked = await db.scalar(text("""
                SELECT EXISTS(
                  SELECT 1 FROM v5_documents d
                    JOIN v5_document_kb_links l ON l.document_id=d.document_id
                   WHERE d.processing_doc_id=:doc AND d.state='active'
                     AND l.kb_id=:kb AND l.state='active'
                )
            """), {"doc": binding.doc_id, "kb": binding.kb_id})
            if not linked:
                raise IncompatibleVectorSpace(
                    "bound Dense resource no longer belongs to the logical document KB"
                )
        count = source.get("total_chunk_count")
        ordered = source.get("ordered_chunk_identity")
        if (not binding.vector_space.compatible_with(vector)
                or not version.vector_space.compatible_with(vector)
                or snapshot.get("embedding_id") != str(binding.embedding_id)
                or authority.get("doc_id") != str(binding.doc_id)
                or source.get("doc_id") != str(binding.doc_id)
                or source.get("chunk_build_id") != str(binding.build_id)
                or type(count) is not int or count <= 0
                or not isinstance(ordered, list) or len(ordered) != count):
            raise InvalidIndexVersion("Dense run identity conflicts with the bound snapshot")

        try:
            identity = target_identity(
                kb_id=physical_kb_id,
                embedding_id=binding.embedding_id,
                generation=binding.dense_generation,
                attempt_id=binding.attempt_id,
                spec=compute,
                manifest_sha=manifest_sha,
            )
            dense_scope = target_scope(snapshot["database"], identity, row["namespace"])
            markdown_id = _build_markdown_id(row["build_snapshot"])
            expected_key = (
                f"cdp-dense/1/{snapshot['database']}/g{binding.dense_generation}/"
                f"d1_{dense_scope}"
            )
            if (identity["space_fp"] != binding.vector_space.identity
                    or dense_scope != binding.dense_scope
                    or expected_key != binding.object_key):
                raise InvalidIndexVersion("Dense Scope or object locator conflicts with its snapshot")
            scope = DenseScope(
                database=snapshot["database"],
                collection="d1_" + dense_scope,
                scope=dense_scope,
                kb_id=physical_kb_id,
                doc_id=binding.doc_id,
                markdown_id=markdown_id,
                build_id=binding.build_id,
                embedding_id=binding.embedding_id,
                generation=binding.dense_generation,
                attempt_id=binding.attempt_id,
                dimension=binding.vector_space.dimension,
                metric=binding.vector_space.metric,
                chunk_count=count,
                compute_fp=identity["compute_fp"],
                manifest_sha=manifest_text,
                space_fp=binding.vector_space.identity,
            )
        except InvalidIndexVersion:
            raise
        except (KeyError, TypeError, ValueError, IncompatibleVectorSpace) as exc:
            raise InvalidIndexVersion("Dense query target is invalid") from exc
        resolved.append(QueryIndexResource(
            binding.stored_object_id, scope, binding_kb_id=binding.kb_id,
        ))
    return tuple(resolved)


async def mark_ready(db, version: IndexVersionRecord) -> IndexVersionRecord:
    row = (await db.execute(text("""
        UPDATE v5_dense_index_versions
           SET state='ready',validated_at=clock_timestamp()
         WHERE index_version_id=:version AND state='building'
        RETURNING *
    """), {"version": version.index_version_id})).mappings().one_or_none()
    if row is None:
        raise IndexVersionConflict("IndexVersion cannot transition to ready")
    return _version_from_row(row)


async def lock_current(db, scope_id: UUID) -> CurrentIndex | None:
    row = (await db.execute(text("""
        SELECT * FROM v5_index_current_versions
         WHERE scope_id=:scope FOR UPDATE
    """), {"scope": scope_id})).mappings().one_or_none()
    if row is None:
        return None
    return CurrentIndex(
        row["scope_id"], row["index_version_id"], row["generation"], row["rev"],
    )


async def move_states_and_pointer(db, *, current: CurrentIndex | None,
                                  target: IndexVersionRecord) -> CurrentIndex:
    if current is not None:
        result = await db.execute(text("""
            UPDATE v5_dense_index_versions
               SET state='historical'
             WHERE index_version_id=:version AND state='current'
        """), {"version": current.index_version_id})
        if result.rowcount != 1:
            raise IndexVersionConflict("Current Pointer does not identify a current version")
    changed = await db.execute(text("""
        UPDATE v5_dense_index_versions
           SET state='current',activated_at=clock_timestamp()
         WHERE index_version_id=:version
           AND state IN ('ready','historical')
        RETURNING index_version_id
    """), {"version": target.index_version_id})
    if changed.scalar_one_or_none() is None:
        raise IndexVersionConflict("target IndexVersion is not switchable")
    if current is None:
        inserted = (await db.execute(text("""
            INSERT INTO v5_index_current_versions(
                scope_id,index_version_id,generation,rev,switched_at
            ) VALUES(:scope,:version,:generation,1,clock_timestamp())
            ON CONFLICT (scope_id) DO NOTHING
            RETURNING *
        """), {
            "scope": target.scope_id,
            "version": target.index_version_id,
            "generation": target.generation,
        })).mappings().one_or_none()
        if inserted is None:
            raise IndexVersionConflict("Current Pointer was installed concurrently")
        return CurrentIndex(
            inserted["scope_id"], inserted["index_version_id"],
            inserted["generation"], inserted["rev"],
        )
    updated = (await db.execute(text("""
        UPDATE v5_index_current_versions
           SET index_version_id=:version,generation=:generation,
               rev=rev+1,switched_at=clock_timestamp()
         WHERE scope_id=:scope AND index_version_id=:expected
        RETURNING *
    """), {
        "scope": target.scope_id,
        "version": target.index_version_id,
        "generation": target.generation,
        "expected": current.index_version_id,
    })).mappings().one_or_none()
    if updated is None:
        raise IndexVersionConflict("Current Pointer changed during the transaction")
    return CurrentIndex(
        updated["scope_id"], updated["index_version_id"],
        updated["generation"], updated["rev"],
    )


async def read_current(db, scope_id: UUID, *, lock: bool = False) -> CurrentIndex | None:
    if lock:
        return await lock_current(db, scope_id)
    row = (await db.execute(text("""
        SELECT * FROM v5_index_current_versions WHERE scope_id=:scope
    """), {"scope": scope_id})).mappings().one_or_none()
    if row is None:
        return None
    return CurrentIndex(
        row["scope_id"], row["index_version_id"], row["generation"], row["rev"],
    )

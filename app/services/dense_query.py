"""Authorized, typed reads over verified S7.5 dense staging scopes.

The principal comes from Assets (an already authenticated context). Callers
provide typed identifiers only. This is an internal service, not a Retrieval
API, and it never installs or reads a formal retrieval pointer.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from uuid import UUID

from anyio import to_thread
from sqlalchemy import bindparam, select, text

from app.models.knowledge import KBDocument as Doc, KnowledgeBase as KB
from app.repositories.assets import Hidden
from app.services.authorization import ResourcePredicates
from app.services.dense_contract import InvalidDense, target_identity, target_scope
from app.services.embedding_contract import (
    FORMAT, IMPLEMENTATION, REVISION, Space,
)
from app.services.knowledge import Knowledge
from app.services.milvus_filter import (
    DenseFilter, DenseScope, build_filter_plan, validate_scope_row,
)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_SCOPE_SQL = """SELECT r.run_id, r.publish_generation AS generation, r.snapshot,
       s.stage_id, s.winner_id AS attempt_id, s.fencing_token AS stage_token,
       a.fencing_token AS attempt_token, a.namespace,
       e.embedding_id, e.dim, e.model_rev,
       b.build_id, b.markdown_id, b.count AS chunk_count,
       d.kb_document_id AS doc_id, d.kb_id
FROM v5_runs r
JOIN v5_stages s ON s.run_id=r.run_id AND s.doc_id=r.doc_id
JOIN v5_attempts a ON a.run_id=r.run_id AND a.stage_id=s.stage_id
JOIN v5_stage_artifacts i ON i.stage_id=s.stage_id AND i.direction='input'
JOIN v5_embeddings e ON e.embedding_id=i.artifact_id AND e.doc_id=r.doc_id
JOIN v5_chunk_builds b ON b.doc_id=e.doc_id AND b.build_id=e.build_id
JOIN kb_documents d ON d.kb_document_id=r.doc_id
WHERE r.target=4 AND r.run_state='succeeded' AND NOT r.publish_eligible
  AND r.completed_mask=7
  AND s.step='embedding_index' AND s.partition='root' AND s.state='succeeded'
  AND s.winner_id=a.attempt_id AND s.fencing_token=a.fencing_token
  AND a.state='succeeded' AND a.namespace IS NOT NULL
  AND i.slot='embedding/root'
  AND r.snapshot->>'kind'='cdp-dense/1'
  AND r.snapshot->>'database'=:database
  AND r.snapshot->>'embedding_id'=e.embedding_id::text
  AND r.snapshot->'compute'->'source'->>'doc_id'=r.doc_id::text
  AND r.snapshot->'compute'->'source'->>'chunk_build_id'=b.build_id::text
  AND r.snapshot#>>'{authority,doc_id}'=r.doc_id::text
  AND r.snapshot#>>'{authority,kb_id}'=d.kb_id::text
  AND r.doc_id IN :docs
"""


@dataclass(frozen=True, slots=True)
class DenseQueryRow:
    scope: DenseScope
    metadata: dict


@dataclass(frozen=True, slots=True)
class DenseQueryResult:
    scopes: tuple[DenseScope, ...]
    rows: tuple[DenseQueryRow, ...]


@dataclass(frozen=True, slots=True)
class DenseSearchHit:
    scope: DenseScope
    pk: int
    distance: float
    metadata: dict


@dataclass(frozen=True, slots=True)
class DenseSearchResult:
    scopes: tuple[DenseScope, ...]
    hits: tuple[DenseSearchHit, ...]


def _mapping(value, name):
    if not isinstance(value, dict):
        raise InvalidDense(f"invalid snapshot {name}")
    return value


def _uuid(value, name):
    try:
        return value if type(value) is UUID else UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        raise InvalidDense(f"invalid {name}") from None


def _scope_from_row(row, database):
    if row["stage_token"] != row["attempt_token"] or not isinstance(row["namespace"], str):
        raise InvalidDense("attempt namespace or fencing mismatch")
    if row["model_rev"] != REVISION:
        raise InvalidDense("unsupported embedding revision")
    snapshot = _mapping(row["snapshot"], "root")
    if (snapshot.get("kind") != "cdp-dense/1" or snapshot.get("database") != database
            or snapshot.get("mock_only") is not True
            or snapshot.get("embedding_id") != str(row["embedding_id"])):
        raise InvalidDense("snapshot identity mismatch")
    spec = _mapping(snapshot.get("compute"), "compute")
    source = _mapping(spec.get("source"), "source")
    options = _mapping(spec.get("options"), "options")
    model = _mapping(spec.get("model"), "model")
    authority = _mapping(snapshot.get("authority"), "authority")
    if (spec.get("kind") != "embedding" or spec.get("slot") != "root"
            or spec.get("implementation") != IMPLEMENTATION
            or spec.get("schema") != "mock-bundle/1"
            or model.get("revision") != REVISION
            or options.get("dtype") != "float32"
            or options.get("payload_format") != FORMAT):
        raise InvalidDense("unsupported embedding contract")
    if (source.get("doc_id") != str(row["doc_id"])
            or source.get("chunk_build_id") != str(row["build_id"])
            or authority.get("kb_id") != str(row["kb_id"])
            or authority.get("doc_id") != str(row["doc_id"])):
        raise InvalidDense("logical lineage mismatch")
    parents = spec.get("parents")
    if (not isinstance(parents, list) or not parents
            or parents[0][:2] != ["build", str(row["build_id"])]):
        raise InvalidDense("build parent mismatch")
    options_space = Space(
        options.get("dimension"), options.get("binding_rev"), options.get("shard_size"),
        options.get("metric"),
    )
    items = source.get("ordered_chunk_identity")
    if (options_space.dimension != row["dim"] or row["dim"] <= 0
            or not isinstance(items, list) or len(items) != row["chunk_count"]
            or source.get("total_chunk_count") != row["chunk_count"]):
        raise InvalidDense("embedding dimension or count mismatch")
    manifest_sha = snapshot.get("manifest_sha")
    if not isinstance(manifest_sha, str) or not _HEX64.fullmatch(manifest_sha):
        raise InvalidDense("invalid manifest digest")
    generation = row["generation"]
    attempt_id = _uuid(row["attempt_id"], "attempt")
    kb_id = _uuid(row["kb_id"], "kb_id")
    doc_id = _uuid(row["doc_id"], "doc_id")
    markdown_id = _uuid(row["markdown_id"], "markdown_id")
    build_id = _uuid(row["build_id"], "build_id")
    embedding_id = _uuid(row["embedding_id"], "embedding_id")
    if type(generation) is not int or generation <= 0:
        raise InvalidDense("invalid generation")
    identity = target_identity(
        kb_id=kb_id, embedding_id=embedding_id,
        generation=generation, attempt_id=attempt_id, spec=spec,
        manifest_sha=bytes.fromhex(manifest_sha),
    )
    scope = target_scope(database, identity, row["namespace"])
    return DenseScope(
        database=database, collection="d1_" + scope, scope=scope,
        kb_id=kb_id, doc_id=doc_id, markdown_id=markdown_id,
        build_id=build_id, embedding_id=embedding_id,
        generation=generation, attempt_id=attempt_id,
        dimension=options_space.dimension, metric=options_space.metric,
        chunk_count=row["chunk_count"], compute_fp=identity["compute_fp"],
        manifest_sha=manifest_sha, space_fp=identity["space_fp"],
    )


class AuthorizedDenseQuery(Knowledge):
    """Resolve authorized physical scopes and enforce Milvus metadata filters."""

    def __init__(self, assets, adapter):
        super().__init__(assets)
        self.adapter = adapter

    async def _authorized_pairs(self, request):
        policy = ResourcePredicates(self.actor)
        statement = (
            select(Doc.kb_document_id, Doc.kb_id)
            .select_from(Doc)
            .join(KB, KB.kb_id == Doc.kb_id)
            .where(policy.library("view"), policy.document("search"))
        )
        if request.kb_id is not None:
            statement = statement.where(Doc.kb_id == request.kb_id)
        if request.doc_id is not None:
            statement = statement.where(Doc.kb_document_id == request.doc_id)
        pairs = [(_uuid(doc_id, "authorized document"), _uuid(kb_id, "authorized KB"))
                 for doc_id, kb_id in (await self.db.execute(statement)).all()]
        for doc_id, kb_id in pairs:
            self.assets.checks.require(
                Doc, doc_id, policy.document("search") & (Doc.kb_id == kb_id)
            )
            self.assets.checks.require(KB, kb_id, policy.library("view"))
        # S7.8 documents may be linked to several KBs. Public links keep the
        # existing explicit-Document requirement; private links may use the
        # linked KB's view policy. A document-level deny always wins.
        logical = (await self.db.execute(text("""
            SELECT v.processing_doc_id,l.kb_id
              FROM v5_documents v
              JOIN v5_document_kb_links l ON l.document_id=v.document_id
              JOIN v5_knowledge_bases link_kb ON link_kb.kb_id=l.kb_id
             WHERE v.state='active' AND l.state='active' AND l.retrieval_enabled
               AND NOT EXISTS(
                 SELECT 1 FROM resource_grants g
                  WHERE g.grantee_id=:actor AND g.doc_id=v.processing_doc_id
                    AND g.action IN ('view','search') AND g.effect='deny'
                    AND g.revoked_at IS NULL
                    AND (g.expiry IS NULL OR g.expiry>clock_timestamp())
               )
               AND (
                 link_kb.visibility='private'
                 OR EXISTS(
                   SELECT 1 FROM resource_grants g
                    WHERE g.grantee_id=:actor AND g.doc_id=v.processing_doc_id
                      AND g.action='view' AND g.effect='allow' AND g.revoked_at IS NULL
                      AND (g.expiry IS NULL OR g.expiry>clock_timestamp())
                 )
               )
               AND (CAST(:request_kb AS uuid) IS NULL
                    OR l.kb_id=CAST(:request_kb AS uuid))
               AND (CAST(:request_doc AS uuid) IS NULL
                    OR v.processing_doc_id=CAST(:request_doc AS uuid))
        """), {
            "actor": self.actor,
            "request_kb": request.kb_id,
            "request_doc": request.doc_id,
        })).mappings().all()
        for row in logical:
            doc_id = _uuid(row["processing_doc_id"], "authorized logical document")
            kb_id = _uuid(row["kb_id"], "authorized linked KB")
            if not await self.db.scalar(select(KB.kb_id).where(
                    KB.kb_id == kb_id, policy.library("view"))):
                continue
            self.assets.checks.require(KB, kb_id, policy.library("view"))
            pair = (doc_id, kb_id)
            if pair not in pairs:
                pairs.append(pair)
        return pairs

    async def _resolve_in_transaction(self, request):
        self.assets.active()
        pairs = await self._authorized_pairs(request)
        if not pairs:
            return ()
        by_doc = {doc_id: kb_id for doc_id, kb_id in pairs}
        clauses = [_SCOPE_SQL]
        parameters = {
            "docs": list(by_doc),
            "database": self.adapter.database,
        }
        if request.markdown_id is not None:
            clauses.append("AND b.markdown_id=:markdown_id")
            parameters["markdown_id"] = request.markdown_id
        if request.build_id is not None:
            clauses.append("AND b.build_id=:build_id")
            parameters["build_id"] = request.build_id
        if request.embedding_id is not None:
            clauses.append("AND e.embedding_id=:embedding_id")
            parameters["embedding_id"] = request.embedding_id
        if request.generation is not None:
            clauses.append("AND r.publish_generation=:generation")
            parameters["generation"] = request.generation
        statement = text("\n".join(clauses)).bindparams(bindparam("docs", expanding=True))
        rows = (await self.db.execute(statement, parameters)).mappings().all()
        scopes = {}
        for row in rows:
            row_doc = _uuid(row["doc_id"], "row document")
            row_kb = _uuid(row["kb_id"], "row KB")
            if by_doc.get(row_doc) != row_kb:
                raise InvalidDense("scope crossed an authorized document boundary")
            snapshot = _mapping(row["snapshot"], "root")
            authority = _mapping(snapshot.get("authority"), "authority")
            if (authority.get("doc_id") != str(row_doc)
                    or authority.get("kb_id") != str(row_kb)):
                raise InvalidDense("snapshot authority mismatch")
            scope = _scope_from_row(row, self.adapter.database)
            if request.scope is not None and scope.scope != request.scope:
                continue
            if scope.scope in scopes:
                raise InvalidDense("duplicate physical scope mapping")
            scopes[scope.scope] = scope
        return tuple(scopes[key] for key in sorted(scopes))

    async def _verify_chunks_in_transaction(self, physical):
        self.assets.active()
        for scope, rows in physical:
            if len(rows) != scope.chunk_count:
                raise InvalidDense("filtered read did not return the complete target")
            seqs = [row["seq"] for row in rows]
            if len(set(seqs)) != len(seqs) or sorted(seqs) != list(range(scope.chunk_count)):
                raise InvalidDense("filtered read has missing or duplicate sequences")
            actual = (await self.db.execute(
                text("SELECT chunk_id,seq,sha FROM v5_chunks WHERE build_id=:build "
                     "AND seq IN :seqs ORDER BY seq").bindparams(
                         bindparam("seqs", expanding=True)),
                {"build": scope.build_id, "seqs": seqs},
            )).mappings().all()
            expected = {
                (row["seq"], str(row["chunk_id"]), bytes(row["sha"]).hex())
                for row in actual
            }
            observed = {
                (row["seq"], row["chunk_id"], row["chunk_sha"])
                for row in rows
            }
            if expected != observed or len(observed) != scope.chunk_count:
                raise InvalidDense("Milvus rows do not match persisted chunks")

    async def _recheck(self, request, scopes, physical):
        async with self.assets.transaction():
            current = await self._resolve_in_transaction(request)
            current_by_scope = {item.scope: item for item in current}
            for scope in scopes:
                if current_by_scope.get(scope.scope) != scope:
                    raise Hidden
            await self._verify_chunks_in_transaction(physical)

    async def query(self, request: DenseFilter) -> DenseQueryResult:
        if type(request) is not DenseFilter:
            raise InvalidDense("a typed DenseFilter is required")
        async with self.assets.transaction():
            scopes = await self._resolve_in_transaction(request)
        if not scopes:
            return DenseQueryResult((), ())
        plans = [build_filter_plan(scope, request) for scope in scopes]

        def read_physical():
            result = []
            for plan in plans:
                rows = [
                    validate_scope_row(plan.target, row)
                    for row in self.adapter.filtered_rows(plan)
                ]
                result.append((plan.target, rows))
            return result

        physical = await to_thread.run_sync(read_physical)
        await self._recheck(request, scopes, physical)
        flattened = tuple(
            DenseQueryRow(scope, row)
            for scope, rows in physical
            for row in rows
        )
        return DenseQueryResult(tuple(scopes), flattened)

    async def search(self, request: DenseFilter, vector, *, top_k=20) -> DenseSearchResult:
        if (type(request) is not DenseFilter or request.scope is None
                or type(top_k) is not int or not 1 <= top_k <= 1024):
            raise InvalidDense("search requires an exact scope and bounded top_k")
        async with self.assets.transaction():
            scopes = await self._resolve_in_transaction(request)
        if not scopes:
            return DenseSearchResult((), ())
        if len(scopes) != 1:
            raise InvalidDense("search scope is not unique")
        plan = build_filter_plan(scopes[0], request)
        raw_hits = await to_thread.run_sync(
            self.adapter.filtered_search, plan, vector, top_k
        )
        physical = [(scopes[0], [hit["metadata"] for hit in raw_hits])]
        await self._recheck_search(request, scopes, physical)
        return DenseSearchResult(scopes, tuple(
            DenseSearchHit(scopes[0], hit["pk"], hit["distance"], hit["metadata"])
            for hit in raw_hits
        ))

    async def _recheck_search(self, request, scopes, physical):
        async with self.assets.transaction():
            current = await self._resolve_in_transaction(request)
            current_by_scope = {item.scope: item for item in current}
            if any(current_by_scope.get(scope.scope) != scope for scope in scopes):
                raise Hidden
            for scope, rows in physical:
                self.assets.active()
                for row in rows:
                    validate_scope_row(scope, row)
            # Search returns only top_k; verify the selected rows against chunks.
            for scope, rows in physical:
                if not rows:
                    continue
                seqs = [row["seq"] for row in rows]
                actual = (await self.db.execute(
                    text("SELECT chunk_id,seq,sha FROM v5_chunks WHERE build_id=:build "
                         "AND seq IN :seqs").bindparams(bindparam("seqs", expanding=True)),
                    {"build": scope.build_id, "seqs": seqs},
                )).mappings().all()
                expected = {(r["seq"], str(r["chunk_id"]), bytes(r["sha"]).hex()) for r in actual}
                observed = {(r["seq"], r["chunk_id"], r["chunk_sha"]) for r in rows}
                if expected != observed:
                    raise InvalidDense("Milvus search rows do not match persisted chunks")

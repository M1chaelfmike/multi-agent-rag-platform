"""Derive Document Embedding freshness from persisted artifacts and snapshots."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import bindparam, text

from app.repositories import index_versions as index_repo
from app.services.document_lineage import VerifiedBuild, effective_builds
from app.services.document_management import historical_chunkers
from app.services.embedding_profile import (
    EmbeddingProfile,
    EmbeddingProfileCatalog,
    load_embedding_profile_catalog,
)
from app.services.embedding_resources import (
    EmbeddingArtifact,
    embedding_rows_by_builds,
    valid_sealed_dense_for_embedding,
)
from app.services.index_version_contract import IndexVersionError


FreshnessStatus = Literal[
    "CURRENT",
    "OUTDATED",
    "UPDATING",
    "PARTIAL",
    "FAILED",
    "NO_CHUNK_BUILD",
]


@dataclass(frozen=True)
class BuildFreshness:
    build_id: UUID
    build_code: str
    label: str
    strategy_id: str
    strategy_revision: str
    chunk_count: int
    covered: bool
    embedding_ready: bool
    dense_ready: bool
    current_ready: bool
    embedding_id: UUID | None = None
    stored_object_id: UUID | None = None
    reason: str | None = None

    def public(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "build_code": self.build_code,
            "label": self.label,
            "strategy_id": self.strategy_id,
            "strategy_revision": self.strategy_revision,
            "chunk_count": self.chunk_count,
            "state": "CURRENT" if self.covered else "OUTDATED",
            "embedding_ready": self.embedding_ready,
            "dense_ready": self.dense_ready,
            "current_ready": self.current_ready,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DocumentEmbeddingFreshness:
    document_id: UUID
    processing_doc_id: UUID
    current_source_version_id: UUID | None
    status: FreshnessStatus
    default_profile: EmbeddingProfile | None
    default_profile_error: str | None
    effective_build_count: int
    covered_build_count: int
    missing_embedding_count: int
    milvus_not_ready_count: int
    required_kb_count: int
    last_updated_at: datetime | None
    latest_refresh_run_number: int | None = None
    latest_refresh_state: str | None = None
    latest_refresh_error: str | None = None
    active_refresh_run_number: int | None = None
    builds: tuple[BuildFreshness, ...] = ()

    def public(self, *, catalog: EmbeddingProfileCatalog | None = None) -> dict[str, Any]:
        default = None
        if self.default_profile is not None:
            default = self.default_profile.public(
                is_default=(
                    catalog is None
                    or (
                        catalog.default_profile is not None
                        and catalog.default_profile.key == self.default_profile.key
                    )
                )
            )
        return {
            "document_id": self.document_id,
            "status": self.status,
            "default_profile": default,
            "default_profile_error": self.default_profile_error,
            "effective_build_count": self.effective_build_count,
            "covered_build_count": self.covered_build_count,
            "missing_embedding_count": self.missing_embedding_count,
            "milvus_not_ready_count": self.milvus_not_ready_count,
            "required_kb_count": self.required_kb_count,
            "last_updated_at": self.last_updated_at,
            "latest_refresh_run_number": self.latest_refresh_run_number,
            "latest_refresh_state": self.latest_refresh_state,
            "latest_refresh_error": self.latest_refresh_error,
            "active_refresh_run_number": self.active_refresh_run_number,
            "builds": [item.public() for item in self.builds],
        }


def _completed_build_stage(builds: list[BuildFreshness]) -> str:
    """Highest common milestone across the effective builds of this source."""
    if not builds:
        raise ValueError("Expected at least one effective build")
    if all(b.embedding_ready and b.dense_ready and b.current_ready for b in builds):
        return "PUBLISHED"
    if all(b.embedding_ready and b.dense_ready for b in builds):
        return "MILVUS"
    if all(b.embedding_ready for b in builds):
        return "EMBEDDING"
    return "CHUNK"


async def completed_document_stage(db, result: DocumentEmbeddingFreshness) -> str | None:
    if result.current_source_version_id is None:
        return None
    # Captioning preserves markdown_kind. Its producing run identifies the enhancement.
    rows = (await db.execute(text("""
        SELECT b.build_id, r.snapshot->>'markdown_kind' AS kind
          FROM v5_document_markdown_versions mv
          JOIN v5_artifacts a ON a.artifact_id=mv.markdown_id AND a.doc_id=:processing
           AND a.kind='markdown' AND a.state='verified'
          JOIN stored_objects o ON o.object_id=a.object_id AND o.generation=a.generation
           AND o.state='live'
          LEFT JOIN v5_runs r ON r.run_id=mv.pipeline_run_id AND r.doc_id=a.doc_id
          LEFT JOIN v5_chunk_builds b ON b.markdown_id=mv.markdown_id AND b.doc_id=a.doc_id
         WHERE mv.document_id=:doc AND mv.source_version_id=:source
    """), {"doc": result.document_id, "source": result.current_source_version_id,
           "processing": result.processing_doc_id})).mappings().all()
    valid_ids = {row["build_id"] for row in rows}
    builds = [build for build in result.builds if build.build_id in valid_ids]
    if builds:
        return _completed_build_stage(builds)
    if any(row["kind"] == "vlm_captioned" for row in rows):
        return "VLM_CAPTION"
    return "MARKDOWN" if rows else "UPLOAD"


async def _strategy_names() -> dict[str, str]:
    return {item.strategy_id: item.display_name for item in historical_chunkers()}


async def _current_bindings(
    db,
    *,
    processing_doc_id: UUID,
    build_ids: list[UUID],
    required_kb_ids: list[UUID],
    profile: EmbeddingProfile,
) -> tuple[set[tuple[UUID, UUID, UUID, UUID]], dict[UUID, datetime]]:
    """Return validated current-pointer bindings keyed by KB/build/embedding/object."""
    if not build_ids or not required_kb_ids:
        return set(), {}
    rows = (await db.execute(text("""
        SELECT sc.kb_id,cp.index_version_id,r.build_id,r.embedding_id,
               r.stored_object_id,cp.switched_at
          FROM v5_index_current_versions cp
          JOIN v5_dense_index_versions iv
            ON iv.index_version_id=cp.index_version_id
           AND iv.scope_id=cp.scope_id AND iv.state='current'
          JOIN v5_index_publication_scopes sc ON sc.scope_id=cp.scope_id
          JOIN v5_index_version_resources r
            ON r.index_version_id=iv.index_version_id
         WHERE sc.kb_id IN :kbs
           AND sc.vector_space_id=:profile_key
           AND r.doc_id=:doc
           AND r.build_id IN :builds
    """).bindparams(
        bindparam("kbs", expanding=True),
        bindparam("builds", expanding=True),
    ), {
        "kbs": required_kb_ids,
        "profile_key": profile.key,
        "doc": processing_doc_id,
        "builds": build_ids,
    })).mappings().all()
    version_ids = list(dict.fromkeys(row["index_version_id"] for row in rows))
    validated: dict[UUID, set[tuple[UUID, UUID, UUID, UUID]]] = {}
    for version_id in version_ids:
        version = await index_repo.get_version(db, version_id)
        if version is None or version.state != "current":
            validated[version_id] = set()
            continue
        try:
            resources = await index_repo.resolve_query_resources(db, version)
        except IndexVersionError:
            validated[version_id] = set()
            continue
        validated[version_id] = {
            (
                resource.binding_kb_id or resource.scope.kb_id,
                resource.scope.build_id,
                resource.scope.embedding_id,
                resource.stored_object_id,
            )
            for resource in resources
            if resource.scope.doc_id == processing_doc_id
            and resource.scope.space_fp == profile.key
        }
    bindings: set[tuple[UUID, UUID, UUID, UUID]] = set()
    switched: dict[UUID, datetime] = {}
    for row in rows:
        key = (
            row["kb_id"], row["build_id"], row["embedding_id"],
            row["stored_object_id"],
        )
        if key in validated.get(row["index_version_id"], set()):
            bindings.add(key)
            switched[row["kb_id"]] = max(
                row["switched_at"], switched.get(row["kb_id"], row["switched_at"]),
            )
    return bindings, switched


async def _last_event_time(db, document_id: UUID) -> datetime | None:
    return await db.scalar(text("""
        SELECT max(created_at) FROM v5_document_processing_events
         WHERE document_id=:doc
           AND (
             stage IN ('EMBEDDING','MILVUS','PUBLISHED')
             OR event_type LIKE 'embedding%'
             OR event_type LIKE 'milvus%'
             OR event_type LIKE 'index.%'
           )
    """), {"doc": document_id})


async def document_embedding_freshness(
    db,
    *,
    document_id: UUID,
    catalog: EmbeddingProfileCatalog | None = None,
    strategy_names: dict[str, str] | None = None,
) -> DocumentEmbeddingFreshness:
    doc = (await db.execute(text("""
        SELECT document_id,processing_doc_id,current_source_version_id,state
          FROM v5_documents WHERE document_id=:doc AND state='active'
    """), {"doc": document_id})).mappings().one_or_none()
    if doc is None:
        raise LookupError(document_id)
    processing_doc_id = doc["processing_doc_id"]
    source_version_id = doc["current_source_version_id"]
    if source_version_id is None:
        return DocumentEmbeddingFreshness(
            document_id=document_id,
            processing_doc_id=processing_doc_id,
            current_source_version_id=None,
            status="NO_CHUNK_BUILD",
            default_profile=(catalog.default_profile if catalog else None),
            default_profile_error=(catalog.default_error if catalog else None),
            effective_build_count=0,
            covered_build_count=0,
            missing_embedding_count=0,
            milvus_not_ready_count=0,
            required_kb_count=0,
            last_updated_at=None,
        )

    names = strategy_names or await _strategy_names()
    builds = await effective_builds(
        db,
        document_id=document_id,
        processing_doc_id=processing_doc_id,
        source_version_id=source_version_id,
        strategy_names=names,
    )
    required_kbs = (await db.execute(text("""
        SELECT kb_id FROM v5_document_kb_links
         WHERE document_id=:doc AND state='active'
         ORDER BY kb_id
    """), {"doc": document_id})).scalars().all()
    catalog = catalog or await load_embedding_profile_catalog(db)
    if not builds:
        return DocumentEmbeddingFreshness(
            document_id=document_id,
            processing_doc_id=processing_doc_id,
            current_source_version_id=source_version_id,
            status="NO_CHUNK_BUILD",
            default_profile=catalog.default_profile,
            default_profile_error=catalog.default_error,
            effective_build_count=0,
            covered_build_count=0,
            missing_embedding_count=0,
            milvus_not_ready_count=0,
            required_kb_count=len(required_kbs),
            last_updated_at=await _last_event_time(db, document_id),
        )

    profile = catalog.default_profile
    embeddings = await embedding_rows_by_builds(
        db, build_ids=[item.build_id for item in builds],
    )
    if profile is None:
        items = tuple(
            BuildFreshness(
                build_id=build.build_id,
                build_code=build.build_code,
                label=build.label,
                strategy_id=build.strategy_id,
                strategy_revision=build.strategy_revision,
                chunk_count=build.chunk_count,
                covered=False,
                embedding_ready=False,
                dense_ready=False,
                current_ready=False,
                reason=catalog.default_error or "DEFAULT_EMBEDDING_PROFILE_UNAVAILABLE",
            )
            for build in builds
        )
        latest, active = await _refresh_run_state(
            db, document_id=document_id, source_version_id=source_version_id,
        )
        status: FreshnessStatus = "FAILED" if latest and latest["state"] == "failed" else "OUTDATED"
        return DocumentEmbeddingFreshness(
            document_id=document_id,
            processing_doc_id=processing_doc_id,
            current_source_version_id=source_version_id,
            status=status,
            default_profile=None,
            default_profile_error=catalog.default_error,
            effective_build_count=len(builds),
            covered_build_count=0,
            missing_embedding_count=len(builds),
            milvus_not_ready_count=len(builds),
            required_kb_count=len(required_kbs),
            last_updated_at=await _last_event_time(db, document_id),
            latest_refresh_run_number=latest["run_number"] if latest else None,
            latest_refresh_state=latest["state"] if latest else None,
            latest_refresh_error=latest["last_error"] if latest else None,
            active_refresh_run_number=active["run_number"] if active else None,
            builds=items,
        )

    bindings, switched_at = await _current_bindings(
        db,
        processing_doc_id=processing_doc_id,
        build_ids=[item.build_id for item in builds],
        required_kb_ids=list(required_kbs),
        profile=profile,
    )
    build_items: list[BuildFreshness] = []
    covered_count = 0
    missing_embedding = 0
    milvus_not_ready = 0
    timestamps: list[datetime] = []

    from app.services.retrieval_text import current
    for build in builds:
        candidates = [
            item for item in embeddings.get(build.build_id, [])
            if current(item.snapshot, strategy_revision=build.strategy_revision) and item.profile.key == profile.key
            and item.profile.vector_space.compatible_with(profile.vector_space)
        ]
        if not candidates:
            missing_embedding += 1
            milvus_not_ready += 1
            build_items.append(BuildFreshness(
                build_id=build.build_id,
                build_code=build.build_code,
                label=build.label,
                strategy_id=build.strategy_id,
                strategy_revision=build.strategy_revision,
                chunk_count=build.chunk_count,
                covered=False,
                embedding_ready=False,
                dense_ready=False,
                current_ready=False,
                reason="EMBEDDING_MISSING",
            ))
            continue

        selected: EmbeddingArtifact | None = None
        selected_object: UUID | None = None
        selected_current = False
        for candidate in candidates:
            object_id = await valid_sealed_dense_for_embedding(
                db,
                processing_doc_id=processing_doc_id,
                build_id=build.build_id,
                embedding_id=candidate.embedding_id,
                profile=profile,
            )
            timestamps.append(candidate.verified_at)
            if object_id is None:
                if selected is None:
                    selected = candidate
                continue
            current_ready = bool(required_kbs) and all(
                (kb_id, build.build_id, candidate.embedding_id, object_id) in bindings
                for kb_id in required_kbs
            )
            selected = candidate
            selected_object = object_id
            selected_current = current_ready
            if current_ready:
                break

        dense_ready = selected_object is not None
        covered = dense_ready and selected_current
        if covered:
            covered_count += 1
        else:
            milvus_not_ready += 1
        reason = None
        if not dense_ready:
            reason = "MILVUS_RESOURCE_MISSING"
        elif not selected_current:
            reason = (
                "INDEX_NOT_CURRENT"
                if required_kbs
                else "NO_RETRIEVAL_ENABLED_KB"
            )
        build_items.append(BuildFreshness(
            build_id=build.build_id,
            build_code=build.build_code,
            label=build.label,
            strategy_id=build.strategy_id,
            strategy_revision=build.strategy_revision,
            chunk_count=build.chunk_count,
            covered=covered,
            embedding_ready=True,
            dense_ready=dense_ready,
            current_ready=selected_current,
            embedding_id=selected.embedding_id if selected else None,
            stored_object_id=selected_object,
            reason=reason,
        ))

    latest, active = await _refresh_run_state(
        db, document_id=document_id, source_version_id=source_version_id,
    )
    if active is not None:
        status = "UPDATING"
    elif covered_count == len(builds):
        status = "CURRENT"
    elif covered_count > 0:
        status = "PARTIAL"
    elif latest is not None and latest["state"] == "failed":
        status = "FAILED"
    else:
        status = "OUTDATED"

    if switched_at:
        timestamps.extend(switched_at.values())
    event_time = await _last_event_time(db, document_id)
    if event_time is not None:
        timestamps.append(event_time)
    return DocumentEmbeddingFreshness(
        document_id=document_id,
        processing_doc_id=processing_doc_id,
        current_source_version_id=source_version_id,
        status=status,
        default_profile=profile,
        default_profile_error=None,
        effective_build_count=len(builds),
        covered_build_count=covered_count,
        missing_embedding_count=missing_embedding,
        milvus_not_ready_count=milvus_not_ready,
        required_kb_count=len(required_kbs),
        last_updated_at=max(timestamps) if timestamps else None,
        latest_refresh_run_number=latest["run_number"] if latest else None,
        latest_refresh_state=latest["state"] if latest else None,
        latest_refresh_error=latest["last_error"] if latest else None,
        active_refresh_run_number=active["run_number"] if active else None,
        builds=tuple(build_items),
    )


async def _refresh_run_state(
    db, *, document_id: UUID, source_version_id: UUID,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    rows = (await db.execute(text("""
        SELECT j.job_id,j.run_number,j.state,j.last_error,j.created_at,
               j.started_at,j.finished_at,e.details
          FROM v5_document_update_jobs j
          JOIN v5_document_processing_entries e ON e.entry_id=j.entry_id
         WHERE j.document_id=:doc AND j.source_version_id=:sv
           AND e.details->>'purpose'='embedding_refresh'
         ORDER BY j.run_number DESC,j.created_at DESC
         LIMIT 8
    """), {"doc": document_id, "sv": source_version_id})).mappings().all()
    latest = dict(rows[0]) if rows else None
    active_row = next(
        (row for row in rows if row["state"] in ("queued", "running")),
        None,
    )
    return latest, dict(active_row) if active_row is not None else None

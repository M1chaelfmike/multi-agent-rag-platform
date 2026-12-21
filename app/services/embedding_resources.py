"""Embedding artifact and sealed Dense resource lookup shared by Phase 5."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from typing import Any
from uuid import UUID

from sqlalchemy import bindparam, text

from app.repositories import index_versions as index_repo
from app.services import retrieval_text
from app.services.embedding_profile import (
    EmbeddingProfile,
    profile_from_artifact_snapshot,
)
from app.services.index_version_contract import IndexVersionError
from app.services.milvus_filter import DenseScope


@dataclass(frozen=True)
class EmbeddingArtifact:
    embedding_id: UUID
    processing_doc_id: UUID
    build_id: UUID
    model_revision: str
    dimension: int
    manifest_sha: bytes
    snapshot: dict[str, Any]
    verified_at: datetime
    profile: EmbeddingProfile

    @property
    def profile_key(self) -> str:
        return self.profile.key

    @property
    def label(self) -> str:
        return embedding_label(self.profile)


@dataclass(frozen=True)
class ValidIndexResource:
    embedding_id: UUID
    index_version_id: UUID
    generation: int
    index_state: str
    stored_object_id: UUID
    dense_scope: str
    binding_kb_id: UUID
    activated_at: datetime | None
    created_at: datetime | None
    scope: DenseScope
    profile: EmbeddingProfile

    @property
    def index_label(self) -> str:
        return f"Index V{self.generation}"


def embedding_label(profile: EmbeddingProfile) -> str:
    revision = (
        "revision-managed"
        if profile.revision == "provider_managed_unpinned"
        else profile.revision
    )
    return (
        f"{profile.provider_display_name} · {profile.model} · "
        f"{profile.dimension} 维 · {revision}"
    )


async def embeddings_for_build(
    db, *, processing_doc_id: UUID, build_id: UUID,
) -> list[EmbeddingArtifact]:
    rows = (await db.execute(text("""
        SELECT e.embedding_id,e.doc_id,e.build_id,e.model_rev,e.dim,
               e.manifest_sha,a.snapshot,a.verified_at
          FROM v5_embeddings e
          JOIN v5_artifacts a
            ON a.doc_id=e.doc_id AND a.artifact_id=e.embedding_id
           AND a.kind='embedding' AND a.state='verified'
         WHERE e.doc_id=:doc AND e.build_id=:build
         ORDER BY a.verified_at DESC,e.embedding_id
    """), {"doc": processing_doc_id, "build": build_id})).mappings().all()
    result: list[EmbeddingArtifact] = []
    for row in rows:
        profile = profile_from_artifact_snapshot(row["snapshot"])
        if profile is None:
            continue
        if (
            profile.dimension != int(row["dim"])
            or profile.revision != str(row["model_rev"])
        ):
            continue
        result.append(EmbeddingArtifact(
            embedding_id=row["embedding_id"],
            processing_doc_id=row["doc_id"],
            build_id=row["build_id"],
            model_revision=row["model_rev"],
            dimension=int(row["dim"]),
            manifest_sha=bytes(row["manifest_sha"]),
            snapshot=row["snapshot"],
            verified_at=row["verified_at"],
            profile=profile,
        ))
    return result


async def embeddings_for_profile(
    db, *, processing_doc_id: UUID, build_id: UUID, profile: EmbeddingProfile,
) -> list[EmbeddingArtifact]:
    return [
        item for item in await embeddings_for_build(
            db, processing_doc_id=processing_doc_id, build_id=build_id,
        )
        if item.profile.key == profile.key
        and item.profile.vector_space.compatible_with(profile.vector_space)
    ]


async def valid_index_resource_for_embedding(
    db,
    *,
    processing_doc_id: UUID,
    build_id: UUID,
    embedding_id: UUID,
    profile: EmbeddingProfile,
    kb_id: UUID | None = None,
    version_cache: dict[UUID, Any] | None = None,
) -> ValidIndexResource | None:
    """Require a live current pointer, including when addressing a build by ID."""
    rows = (await db.execute(text("""
        SELECT iv.index_version_id
          FROM v5_index_version_resources r
          JOIN v5_artifacts a ON a.artifact_id=r.embedding_id AND a.doc_id=r.doc_id
            AND a.kind='embedding' AND a.state='verified'
          JOIN v5_index_current_versions cp ON cp.index_version_id=r.index_version_id
          JOIN v5_dense_index_versions iv
            ON iv.index_version_id=r.index_version_id
         WHERE r.doc_id=:doc AND r.build_id=:build AND r.embedding_id=:emb
           AND iv.state='current' AND cp.scope_id=iv.scope_id AND cp.generation=iv.generation
           AND (CAST(:kb AS uuid) IS NULL OR iv.kb_id=CAST(:kb AS uuid))
           AND a.snapshot->'compute'->'source'->'projection' = CAST(:projection AS jsonb)
         ORDER BY
                  iv.activated_at DESC NULLS LAST,
                  iv.generation DESC,
                  iv.index_version_id
    """), {
        "doc": processing_doc_id,
        "build": build_id,
        "emb": embedding_id,
        "kb": kb_id,
        "projection": json.dumps(dict(version=retrieval_text.BUDGET,
                                      parameters=retrieval_text.parameters(retrieval_text.BUDGET))),
    })).scalars().all()
    cache = version_cache if version_cache is not None else {}
    for version_id in dict.fromkeys(rows):
        if version_id in cache:
            resolved = cache[version_id]
        else:
            version = await index_repo.get_version(db, version_id)
            if version is None or version.state != "current":
                cache[version_id] = None
                continue
            try:
                resources = await index_repo.resolve_query_resources(
                    db, version, allow_historical=False,
                )
            except IndexVersionError:
                cache[version_id] = None
                continue
            cache[version_id] = (version, resources)
            resolved = cache[version_id]
        if resolved is None:
            continue
        version, resources = resolved
        for resource in resources:
            scope = resource.scope
            if (
                scope.doc_id != processing_doc_id
                or scope.build_id != build_id
                or scope.embedding_id != embedding_id
                or scope.space_fp != profile.key
                or scope.dimension != profile.dimension
                or scope.metric != profile.metric
            ):
                continue
            return ValidIndexResource(
                embedding_id=embedding_id,
                index_version_id=version.index_version_id,
                generation=version.generation,
                index_state=version.state,
                stored_object_id=resource.stored_object_id,
                dense_scope=scope.scope,
                binding_kb_id=resource.binding_kb_id or scope.kb_id,
                activated_at=version.activated_at,
                created_at=version.validated_at or version.activated_at,
                scope=scope,
                profile=profile,
            )
    return None


async def valid_sealed_dense_for_embedding(
    db,
    *,
    processing_doc_id: UUID,
    build_id: UUID,
    embedding_id: UUID,
    profile: EmbeddingProfile,
    database: str | None = None,
    lock: bool = False,
) -> UUID | None:
    """Find a verified live Milvus resource even before it is published.

    This lets a partially successful refresh retry only missing work instead of
    producing a second physical index for an already verified embedding.
    """
    clauses = [
        "o.backend='milvus'",
        "o.state='live'",
        "r.snapshot->>'kind'='cdp-dense/1'",
        "r.snapshot->>'embedding_id'=CAST(:embedding AS text)",
        "r.snapshot->'compute'=ea.snapshot->'compute'",
    ]
    params: dict[str, Any] = {
        "doc": processing_doc_id,
        "build": build_id,
        "embedding": embedding_id,
    }
    if database is not None:
        clauses.append("r.snapshot->>'database'=:database")
        params["database"] = database
    rows = (await db.execute(text(f"""
        SELECT o.object_id
          FROM stored_objects o
          JOIN v5_attempts a
            ON a.attempt_id=o.attempt_id AND a.state='succeeded'
          JOIN v5_runs r
            ON r.run_id=a.run_id AND r.run_state='succeeded' AND r.target=4
          JOIN v5_stages s
            ON s.run_id=r.run_id AND s.stage_id=a.stage_id
           AND s.step='embedding_index' AND s.state='succeeded'
           AND s.winner_id=a.attempt_id
          JOIN v5_embeddings e
            ON e.embedding_id=:embedding AND e.doc_id=:doc AND e.build_id=:build
          JOIN v5_artifacts ea
            ON ea.doc_id=e.doc_id AND ea.artifact_id=e.embedding_id
           AND ea.kind='embedding' AND ea.state='verified'
         WHERE {" AND ".join(clauses)}
         ORDER BY o.generation DESC, o.object_id
    """), params)).scalars().all()
    for object_id in dict.fromkeys(rows):
        try:
            resource = await index_repo.load_dense_resource(
                db, object_id, expected_kb=None, lock=lock,
            )
        except IndexVersionError:
            continue
        if (
            resource.doc_id == processing_doc_id
            and resource.build_id == build_id
            and resource.embedding_id == embedding_id
            and profile.vector_space.compatible_with(resource.vector_space)
        ):
            return object_id
    return None


async def embedding_rows_by_builds(
    db, *, build_ids: list[UUID],
) -> dict[UUID, list[EmbeddingArtifact]]:
    """Batch helper for coverage/freshness without one query per build."""
    if not build_ids:
        return {}
    rows = (await db.execute(text("""
        SELECT e.embedding_id,e.doc_id,e.build_id,e.model_rev,e.dim,
               e.manifest_sha,a.snapshot,a.verified_at
          FROM v5_embeddings e
          JOIN v5_artifacts a
            ON a.doc_id=e.doc_id AND a.artifact_id=e.embedding_id
           AND a.kind='embedding' AND a.state='verified'
         WHERE e.build_id IN :builds
         ORDER BY e.build_id,a.verified_at DESC,e.embedding_id
    """).bindparams(bindparam("builds", expanding=True)), {
        "builds": build_ids,
    })).mappings().all()
    grouped: dict[UUID, list[EmbeddingArtifact]] = {}
    for row in rows:
        profile = profile_from_artifact_snapshot(row["snapshot"])
        if profile is None:
            continue
        if (
            profile.dimension != int(row["dim"])
            or profile.revision != str(row["model_rev"])
        ):
            continue
        grouped.setdefault(row["build_id"], []).append(EmbeddingArtifact(
            embedding_id=row["embedding_id"],
            processing_doc_id=row["doc_id"],
            build_id=row["build_id"],
            model_revision=row["model_rev"],
            dimension=int(row["dim"]),
            manifest_sha=bytes(row["manifest_sha"]),
            snapshot=row["snapshot"],
            verified_at=row["verified_at"],
            profile=profile,
        ))
    return grouped

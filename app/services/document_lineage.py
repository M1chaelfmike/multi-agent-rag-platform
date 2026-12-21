"""Read-only Document / SourceVersion / ChunkBuild lineage helpers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Any
from uuid import UUID

from sqlalchemy import bindparam, text

from app.services.chunking.build_identity import computation_digest
from app.services.chunking.configuration import REGISTRY, execution_params
from app.services.chunking.contracts import COMPACT_REV, COMPACT_STRATEGY_REV


@dataclass(frozen=True)
class VerifiedBuild:
    build_id: UUID
    processing_doc_id: UUID
    document_id: UUID
    source_version_id: UUID
    markdown_id: UUID
    strategy_id: str
    strategy_revision: str
    chunk_count: int
    verified_at: datetime
    markdown_created_at: datetime
    is_effective: bool
    build_code: str
    label: str
    strategy_display_name: str

    def public(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "build_code": self.build_code,
            "label": self.label,
            "strategy_id": self.strategy_id,
            "strategy_display_name": self.strategy_display_name,
            "strategy_revision": self.strategy_revision,
            "chunk_count": self.chunk_count,
            "verification_state": "verified",
            "created_at": self.verified_at,
            "is_effective": self.is_effective,
        }


def build_code(build_id: UUID) -> str:
    return "CB-" + sha256(str(build_id).encode("utf-8")).hexdigest()[:6].upper()


def _build_from_row(row, *, strategy_names: dict[str, str], effective: bool) -> VerifiedBuild:
    strategy_id = str(row["strategy_id"] or row["strategy_rev"] or "unknown")
    strategy_name = strategy_names.get(strategy_id) or strategy_id
    revision = str(row["algorithm_version"] or row["strategy_rev"] or "")
    if strategy_id == "cdp_native" and revision == COMPACT_STRATEGY_REV:
        strategy_name = "CDP Native V2"
        short_rev = revision
    else:
        short_rev = revision.split("+", 1)[0]
    code = build_code(row["build_id"])
    label = f"{strategy_name} · {code}"
    if short_rev:
        label += f" · {short_rev}"
    return VerifiedBuild(
        build_id=row["build_id"],
        processing_doc_id=row["processing_doc_id"],
        document_id=row["document_id"],
        source_version_id=row["source_version_id"],
        markdown_id=row["markdown_id"],
        strategy_id=strategy_id,
        strategy_revision=revision or strategy_id,
        chunk_count=int(row["count"] or 0),
        verified_at=row["verified_at"],
        markdown_created_at=row["markdown_created_at"],
        is_effective=effective,
        build_code=code,
        label=label,
        strategy_display_name=strategy_name,
    )


def _v2_heads(rows):
    """First verified V2 per document in verification order. Never infer IndexVersion state."""
    heads = {}
    info = REGISTRY.business_info()
    for row in rows:
        if (row["strategy_id"] != "cdp_native" or row["strategy_rev"] != COMPACT_STRATEGY_REV
                or row["algorithm_version"] != COMPACT_STRATEGY_REV
                or row["implementation_rev"] != COMPACT_REV or row["snapshot_impl"] != COMPACT_REV):
            continue
        try:
            params = execution_params(info, dict(strategy_revision=row["strategy_rev"],
                                                 implementation_rev=row["implementation_rev"],
                                                 params=row["build_options"]))
        except ValueError:
            continue
        if computation_digest(params) == bytes(row["params_hash"]):
            heads.setdefault(row["document_id"], row["build_id"])
    return heads


async def verified_builds(
    db,
    *,
    document_id: UUID,
    processing_doc_id: UUID,
    source_version_id: UUID,
    strategy_names: dict[str, str] | None = None,
) -> list[VerifiedBuild]:
    """Return verified non-empty builds for the current SourceVersion.

    Native V2 supersedes the pre-upgrade per-strategy matrix for this source.
    Historical builds remain individually addressable by ID.
    All live searches and refreshes require the effective Native V2 build.
    """
    names = strategy_names or {}
    rows = (await db.execute(text("""
        SELECT :document AS document_id,
               b.build_id,b.doc_id AS processing_doc_id,
               b.markdown_id,b.strategy_rev,b.count,
               ba.verified_at,ba.snapshot AS build_snapshot,
               mv.created_at AS markdown_created_at,
               mv.source_version_id,
               ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
               ba.implementation_rev,b.params_hash,
               ba.snapshot->'compute'->>'implementation' AS snapshot_impl,
               ba.snapshot->'compute'->'options' AS build_options,
               ba.snapshot->'compute'->'model'->>'strategy_rev'
                   AS algorithm_version
          FROM v5_chunk_builds b
          JOIN v5_artifacts ba
            ON ba.doc_id=b.doc_id AND ba.artifact_id=b.build_id
           AND ba.kind='build' AND ba.state='verified'
          JOIN v5_document_markdown_versions mv
            ON mv.document_id=:document
           AND mv.markdown_id=b.markdown_id
           AND mv.source_version_id=:source
         WHERE b.doc_id=:processing AND b.count>0
         ORDER BY COALESCE(
                    ba.snapshot->'compute'->'model'->>'strategy_id',
                    b.strategy_rev
                  ),
                  ba.verified_at DESC,
                  mv.created_at DESC,
                  b.build_id
    """), {
        "document": document_id,
        "processing": processing_doc_id,
        "source": source_version_id,
    })).mappings().all()

    effective_ids = set(_v2_heads(rows).values())
    return [
        _build_from_row(
            row,
            strategy_names=names,
            effective=row["build_id"] in effective_ids,
        )
        for row in rows
    ]


async def effective_builds(
    db,
    *,
    document_id: UUID,
    processing_doc_id: UUID,
    source_version_id: UUID,
    strategy_names: dict[str, str] | None = None,
    strategy_id: str | None = None,
) -> list[VerifiedBuild]:
    items = await verified_builds(
        db,
        document_id=document_id,
        processing_doc_id=processing_doc_id,
        source_version_id=source_version_id,
        strategy_names=strategy_names,
    )
    effective = [item for item in items if item.is_effective]
    if strategy_id is not None:
        effective = [item for item in effective if item.strategy_id == strategy_id]
    return effective


async def verified_build_by_id(
    db,
    *,
    document_id: UUID,
    processing_doc_id: UUID,
    source_version_id: UUID,
    build_id: UUID,
    strategy_names: dict[str, str] | None = None,
) -> VerifiedBuild | None:
    items = await verified_builds(
        db,
        document_id=document_id,
        processing_doc_id=processing_doc_id,
        source_version_id=source_version_id,
        strategy_names=strategy_names,
    )
    return next((item for item in items if item.build_id == build_id), None)


async def effective_builds_batch(
    db,
    *,
    document_ids: list[UUID],
    strategy_names: dict[str, str] | None = None,
    strategy_id: str | None = None,
) -> dict[UUID, list[VerifiedBuild]]:
    """Batch version of ``effective_builds`` for multi-document retrieval."""
    if not document_ids:
        return {}
    names = strategy_names or {}
    rows = (await db.execute(text("""
        SELECT v.document_id,v.processing_doc_id,
               v.current_source_version_id AS source_version_id,
               b.build_id,b.markdown_id,b.strategy_rev,b.count,
               ba.verified_at,
               mv.created_at AS markdown_created_at,
               ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
               ba.implementation_rev,b.params_hash,
               ba.snapshot->'compute'->>'implementation' AS snapshot_impl,
               ba.snapshot->'compute'->'options' AS build_options,
               ba.snapshot->'compute'->'model'->>'strategy_rev'
                   AS algorithm_version
          FROM v5_documents v
          JOIN v5_document_markdown_versions mv
            ON mv.document_id=v.document_id
           AND mv.source_version_id=v.current_source_version_id
          JOIN v5_chunk_builds b ON b.markdown_id=mv.markdown_id AND b.doc_id=v.processing_doc_id
          JOIN v5_artifacts ba
            ON ba.doc_id=b.doc_id AND ba.artifact_id=b.build_id
           AND ba.kind='build' AND ba.state='verified'
         WHERE v.document_id IN :documents
           AND v.state='active' AND b.count>0
         ORDER BY v.document_id,
                  COALESCE(
                    ba.snapshot->'compute'->'model'->>'strategy_id',
                    b.strategy_rev
                  ),
                  ba.verified_at DESC,mv.created_at DESC,b.build_id
    """).bindparams(bindparam("documents", expanding=True)), {
        "documents": document_ids,
    })).mappings().all()
    grouped: dict[UUID, list[VerifiedBuild]] = {}
    heads = _v2_heads(rows)
    for row in rows:
        head = heads.get(row["document_id"])
        if head != row["build_id"]:
            continue
        sid = str(row["strategy_id"] or row["strategy_rev"] or "unknown")
        if strategy_id is not None and sid != strategy_id:
            continue
        grouped.setdefault(row["document_id"], []).append(_build_from_row(
            row, strategy_names=names, effective=True,
        ))
    return grouped

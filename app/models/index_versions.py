"""S7.6 immutable multi-document Dense IndexVersion records."""
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.business import Base


class IndexPublicationScope(Base):
    __tablename__ = "v5_index_publication_scopes"

    scope_id: Mapped[UUID] = mapped_column(primary_key=True)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("v5_knowledge_bases.kb_id"))
    model_identity: Mapped[dict[str, Any]] = mapped_column(JSONB)
    vector_space: Mapped[dict[str, Any]] = mapped_column(JSONB)
    vector_space_id: Mapped[str] = mapped_column(Text)
    binding_rev: Mapped[int] = mapped_column(BigInteger)
    dimension: Mapped[int] = mapped_column(BigInteger)
    metric: Mapped[str] = mapped_column(Text)
    target_space: Mapped[str] = mapped_column(Text)
    next_generation: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PublishedIndexVersion(Base):
    __tablename__ = "v5_dense_index_versions"

    index_version_id: Mapped[UUID] = mapped_column(primary_key=True)
    scope_id: Mapped[UUID] = mapped_column(ForeignKey("v5_index_publication_scopes.scope_id"))
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("v5_knowledge_bases.kb_id"))
    generation: Mapped[int] = mapped_column(BigInteger)
    request_key: Mapped[str] = mapped_column(Text)
    request_digest: Mapped[bytes]
    model_identity: Mapped[dict[str, Any]] = mapped_column(JSONB)
    vector_space: Mapped[dict[str, Any]] = mapped_column(JSONB)
    vector_space_id: Mapped[str] = mapped_column(Text)
    binding_rev: Mapped[int] = mapped_column(BigInteger)
    dimension: Mapped[int] = mapped_column(BigInteger)
    metric: Mapped[str] = mapped_column(Text)
    target_space: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    validated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IndexVersionResource(Base):
    __tablename__ = "v5_index_version_resources"

    index_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("v5_dense_index_versions.index_version_id"), primary_key=True,
    )
    stored_object_id: Mapped[UUID] = mapped_column(
        ForeignKey("stored_objects.object_id"), primary_key=True,
    )
    attempt_id: Mapped[UUID]
    kb_id: Mapped[UUID]
    doc_id: Mapped[UUID]
    build_id: Mapped[UUID]
    embedding_id: Mapped[UUID]
    dense_generation: Mapped[int] = mapped_column(BigInteger)
    dense_scope: Mapped[str] = mapped_column(Text)
    model_identity: Mapped[dict[str, Any]] = mapped_column(JSONB)
    vector_space: Mapped[dict[str, Any]] = mapped_column(JSONB)
    vector_space_id: Mapped[str] = mapped_column(Text)
    binding_rev: Mapped[int] = mapped_column(BigInteger)
    dimension: Mapped[int] = mapped_column(BigInteger)
    metric: Mapped[str] = mapped_column(Text)
    target_space: Mapped[str] = mapped_column(Text)
    object_key: Mapped[str] = mapped_column(Text)
    object_version: Mapped[str] = mapped_column(Text)
    checksum: Mapped[bytes]
    bound_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class CurrentIndexVersion(Base):
    __tablename__ = "v5_index_current_versions"

    scope_id: Mapped[UUID] = mapped_column(
        ForeignKey("v5_index_publication_scopes.scope_id"), primary_key=True,
    )
    index_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("v5_dense_index_versions.index_version_id"),
    )
    generation: Mapped[int] = mapped_column(BigInteger)
    rev: Mapped[int] = mapped_column(BigInteger)
    switched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

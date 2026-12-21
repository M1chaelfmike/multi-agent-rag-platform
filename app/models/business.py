"""P1-02 SQLAlchemy 2.x declarative schema (no engine, no implicit DDL).

PostgreSQL-specific UUID and JSONB are deliberate.  These models define the
business foundation only: no vector collection, user permissions, or RAG yet.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger, CheckConstraint, DateTime, ForeignKey, Index, Integer,
    MetaData, String, Text, UniqueConstraint, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION = {
    'ix': 'ix_%(table_name)s_%(column_0_name)s',
    'uq': 'uq_%(table_name)s_%(column_0_name)s',
    'ck': 'ck_%(table_name)s_%(constraint_name)s',
    'fk': 'fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s',
    'pk': 'pk_%(table_name)s',
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Timestamps:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class KnowledgeBase(Base, Timestamps):
    __tablename__ = 'knowledge_bases'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    settings_json: Mapped[dict[str, Any]] = mapped_column('settings', JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default=text("'active'"))
    __table_args__ = (
        CheckConstraint("status IN ('active','archived')", name='status'),
    )


class SourceFile(Base, Timestamps):
    __tablename__ = 'source_files'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False, server_default=text("'application/pdf'"))
    storage_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default=text("'pending'"))
    bucket: Mapped[str | None] = mapped_column(String(255))
    object_key: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (
        CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name='sha256_format'),
        CheckConstraint('size_bytes >= 0', name='size_nonnegative'),
        CheckConstraint("storage_status IN ('pending','available','failed')", name='storage_status'),
        CheckConstraint("storage_status <> 'available' OR (bucket IS NOT NULL AND object_key IS NOT NULL)", name='available_object'),
    )


class Document(Base, Timestamps):
    __tablename__ = 'documents'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    source_file_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('source_files.id', ondelete='RESTRICT'), unique=True, nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb"))
    doi: Mapped[str | None] = mapped_column(String(255))
    page_count: Mapped[int | None] = mapped_column(Integer)
    language: Mapped[str | None] = mapped_column(String(16))
    document_type: Mapped[str] = mapped_column(String(40), nullable=False, server_default=text("'paper'"))
    metadata_json: Mapped[dict[str, Any]] = mapped_column('metadata', JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    __table_args__ = (CheckConstraint('page_count IS NULL OR page_count > 0', name='page_count_positive'),)


class KnowledgeBaseDocument(Base):
    __tablename__ = 'knowledge_base_documents'
    kb_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('knowledge_bases.id', ondelete='CASCADE'), primary_key=True)
    document_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('documents.id', ondelete='RESTRICT'), primary_key=True)
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    __table_args__ = (Index('ix_kb_documents_document_id', 'document_id'),)


class UploadBatch(Base, Timestamps):
    __tablename__ = 'upload_batches'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    status: Mapped[str] = mapped_column(String(24), nullable=False, server_default=text("'queued'"))
    total_documents: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('0'))
    completed_documents: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('0'))
    failed_documents: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('0'))
    idempotency_key: Mapped[str | None] = mapped_column(String(128), unique=True)
    __table_args__ = (
        CheckConstraint('total_documents >= 0 AND completed_documents >= 0 AND failed_documents >= 0', name='nonnegative_counts'),
        CheckConstraint('completed_documents + failed_documents <= total_documents', name='count_bounds'),
    )


class BatchDocument(Base):
    __tablename__ = 'batch_documents'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    batch_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('upload_batches.id', ondelete='RESTRICT'), nullable=False)
    document_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('documents.id', ondelete='RESTRICT'), nullable=False)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, server_default=text("'queued'"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    __table_args__ = (
        UniqueConstraint('batch_id', 'position', name='uq_batch_documents_position'),
        CheckConstraint('position >= 0', name='position_nonnegative'),
        Index('ix_batch_documents_document_id', 'document_id'),
    )


class ProcessingRun(Base, Timestamps):
    __tablename__ = 'processing_runs'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('documents.id', ondelete='RESTRICT'), nullable=False)
    processing_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    pipeline_version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, server_default=text("'queued'"))
    quality_status: Mapped[str | None] = mapped_column(String(24))
    reuse_eligible: Mapped[bool] = mapped_column(nullable=False, server_default=text('false'))
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # P3-01 worker lease metadata (never infer leases from historical states).
    worker_id: Mapped[str | None] = mapped_column(String(128))
    lease_token: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('0'))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text('3'))
    __table_args__ = (
        Index('ix_processing_runs_claim_ready', 'status', 'next_retry_at', postgresql_where=text("status = 'queued'")),
        Index('ix_processing_runs_lease_expiry', 'status', 'lease_expires_at', postgresql_where=text("status = 'running'")),
        CheckConstraint('attempt_count >= 0', name='attempt_count_nonnegative'),
        CheckConstraint('max_attempts >= 1', name='max_attempts_positive'),
        CheckConstraint('attempt_count <= max_attempts', name='attempt_bounds'),
        Index('ix_processing_runs_doc_fp_status', 'document_id', 'processing_fingerprint', 'status'),
        Index('uq_processing_runs_active_doc_fp', 'document_id', 'processing_fingerprint', unique=True,
              postgresql_where=text("status IN ('queued','running')")),
        CheckConstraint("status IN ('queued','running','completed','failed','interrupted','cancelled')", name='status'),
        CheckConstraint("quality_status IS NULL OR quality_status IN ('passed','needs_review','failed')", name='quality_status'),
        CheckConstraint("reuse_eligible = false OR status = 'completed'", name='eligible_completed'),
    )


class ProcessingStageRun(Base):
    __tablename__ = 'processing_stage_runs'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    processing_run_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('processing_runs.id', ondelete='RESTRICT'), nullable=False)
    stage_name: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    __table_args__ = (
        UniqueConstraint('processing_run_id', 'stage_name', 'attempt', name='uq_stage_run_attempt'),
        CheckConstraint('attempt >= 1', name='attempt_positive'),
        CheckConstraint("status IN ('queued','running','completed','failed','skipped','interrupted')", name='status'),
    )


class DocumentArtifact(Base):
    __tablename__ = 'document_artifacts'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('documents.id', ondelete='RESTRICT'), nullable=False)
    processing_run_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True), ForeignKey('processing_runs.id', ondelete='RESTRICT'))
    artifact_type: Mapped[str] = mapped_column(String(64), nullable=False)
    bucket: Mapped[str] = mapped_column(String(255), nullable=False)
    object_key: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_type: Mapped[str | None] = mapped_column(String(128))
    schema_version: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default=text("'pending'"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        UniqueConstraint('bucket', 'object_key', name='uq_artifacts_object'),
        CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name='sha256_format'),
        CheckConstraint('size_bytes >= 0', name='size_nonnegative'),
        CheckConstraint("status IN ('pending','available','failed')", name='status'),
        Index('ix_artifacts_document_run', 'document_id', 'processing_run_id'),
    )

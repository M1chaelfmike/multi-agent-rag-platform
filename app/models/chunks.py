"""P5-01 records only generated chunks; there are no vectors or indexes here."""
from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class ChunkBase(DeclarativeBase):
    """Isolated P5 metadata; existing P1-only schema tests remain unchanged.

    P5 tables are created via an explicit additive Alembic migration.
    No Base.metadata.create_all() is used.
    """


class ChunkBuild(ChunkBase):
    __tablename__ = 'chunk_builds'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('documents.id', ondelete='RESTRICT'), nullable=False)
    processing_run_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('processing_runs.id', ondelete='RESTRICT'), nullable=False)
    source_artifact_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('document_artifacts.id', ondelete='RESTRICT'), nullable=False)
    markdown_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    chunker_version: Mapped[str] = mapped_column(String(64), nullable=False)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    config_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        UniqueConstraint('processing_run_id', 'chunker_version', 'config_sha256', name='uq_chunk_build_run_config'),
        CheckConstraint("status = 'completed'", name='chunk_build_status'),
        CheckConstraint('chunk_count >= 0', name='chunk_build_count'),
        Index('ix_chunk_build_document', 'document_id'),
    )


class DocumentChunk(ChunkBase):
    __tablename__ = 'document_chunks'
    id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid4)
    chunk_build_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), ForeignKey('chunk_builds.id', ondelete='RESTRICT'), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    heading_path: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    block_kinds: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    source_start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    source_end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    is_oversized: Mapped[bool] = mapped_column(Boolean, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        UniqueConstraint('chunk_build_id', 'chunk_index', name='uq_document_chunks_build_index'),
        CheckConstraint('chunk_index >= 0', name='chunk_index_nonnegative'),
        CheckConstraint('source_start_line >= 1 AND source_end_line >= source_start_line', name='chunk_line_range'),
        CheckConstraint('char_count > 0', name='chunk_nonempty'),
        Index('ix_document_chunks_build', 'chunk_build_id'),
    )

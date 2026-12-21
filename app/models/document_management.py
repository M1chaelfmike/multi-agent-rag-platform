"""S7.8 logical documents. KBs reference these rows through explicit links."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.business import Base


class Document(Base):
    __tablename__ = "v5_documents"

    document_id: Mapped[UUID] = mapped_column(primary_key=True)
    processing_doc_id: Mapped[UUID] = mapped_column(
        ForeignKey("kb_documents.kb_document_id", ondelete="RESTRICT"), unique=True
    )
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("principals.principal_id"))
    name: Mapped[str] = mapped_column(Text)
    extension: Mapped[str] = mapped_column(Text)
    mime_type: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[bytes]
    confidential: Mapped[bool]
    latest_source_revision: Mapped[int] = mapped_column(BigInteger)
    current_source_version_id: Mapped[UUID | None]
    state: Mapped[str] = mapped_column(Text, server_default=text("'active'"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    rev: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))


class DocumentSourceVersion(Base):
    __tablename__ = "v5_document_source_versions"

    source_version_id: Mapped[UUID] = mapped_column(primary_key=True)
    document_id: Mapped[UUID] = mapped_column(ForeignKey("v5_documents.document_id"))
    revision: Mapped[int] = mapped_column(BigInteger)
    content_id: Mapped[UUID] = mapped_column(ForeignKey("contents.content_id"))
    filename: Mapped[str] = mapped_column(Text)
    extension: Mapped[str] = mapped_column(Text)
    mime_type: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[bytes]
    target_stage: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text, server_default=text("'active'"))
    created_by: Mapped[UUID] = mapped_column(ForeignKey("principals.principal_id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DocumentKBLink(Base):
    __tablename__ = "v5_document_kb_links"

    document_id: Mapped[UUID] = mapped_column(primary_key=True)
    kb_id: Mapped[UUID] = mapped_column(primary_key=True)
    added_by: Mapped[UUID] = mapped_column(ForeignKey("principals.principal_id"))
    state: Mapped[str] = mapped_column(Text, server_default=text("'active'"))
    retrieval_enabled: Mapped[bool] = mapped_column(server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DocumentMarkdownVersion(Base):
    __tablename__ = "v5_document_markdown_versions"

    document_id: Mapped[UUID] = mapped_column(primary_key=True)
    source_version_id: Mapped[UUID] = mapped_column(primary_key=True)
    markdown_id: Mapped[UUID] = mapped_column(primary_key=True)
    pipeline_run_id: Mapped[UUID | None]
    markdown_kind: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DocumentProcessingEntry(Base):
    __tablename__ = "v5_document_processing_entries"

    entry_id: Mapped[UUID] = mapped_column(primary_key=True)
    document_id: Mapped[UUID] = mapped_column(ForeignKey("v5_documents.document_id"))
    source_version_id: Mapped[UUID | None]
    kind: Mapped[str] = mapped_column(Text)
    request_key: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text)
    details_json: Mapped[dict] = mapped_column("details", JSONB)
    requested_by: Mapped[UUID] = mapped_column(ForeignKey("principals.principal_id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

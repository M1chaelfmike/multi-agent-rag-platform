"""S2 mappings. 0019 owns the exact checks, partial keys and role grants."""
from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, ForeignKeyConstraint, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.business import Base


def fk(target):
    return ForeignKey(target, ondelete="RESTRICT", onupdate="RESTRICT")


def object_fk():
    return ForeignKeyConstraint(["object_id", "generation"],
                                ["stored_objects.object_id", "stored_objects.generation"],
                                ondelete="RESTRICT", onupdate="RESTRICT")


class Revision:
    rev: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))


class StoredObject(Revision, Base):
    __tablename__ = "stored_objects"
    object_id: Mapped[UUID] = mapped_column(primary_key=True)
    generation: Mapped[int] = mapped_column(BigInteger, unique=True)
    backend: Mapped[str] = mapped_column(Text)
    object_key: Mapped[str] = mapped_column(Text)
    object_version: Mapped[str] = mapped_column(Text)
    checksum: Mapped[bytes]
    size: Mapped[int] = mapped_column(BigInteger)
    state: Mapped[str] = mapped_column(Text)
    attempt_id: Mapped[UUID | None]


class Content(Revision, Base):
    __tablename__ = "contents"
    __table_args__ = (object_fk(),)
    content_id: Mapped[UUID] = mapped_column(primary_key=True)
    domain: Mapped[str] = mapped_column(Text)
    sha256: Mapped[bytes]
    size: Mapped[int] = mapped_column(BigInteger)
    object_id: Mapped[UUID] = mapped_column(unique=True)
    generation: Mapped[int] = mapped_column(BigInteger)
    state: Mapped[str] = mapped_column(Text)


class Asset(Revision, Base):
    __tablename__ = "assets"
    asset_id: Mapped[UUID] = mapped_column(primary_key=True)
    owner_id: Mapped[UUID] = mapped_column(fk("principals.principal_id"))
    content_id: Mapped[UUID] = mapped_column(fk("contents.content_id"))
    name: Mapped[str] = mapped_column(Text)
    ephemeral: Mapped[bool] = mapped_column(server_default=text("false"))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    state: Mapped[str] = mapped_column(Text)
    policy_epoch: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))


class UploadBatch(Base):
    __tablename__ = "asset_upload_batches"
    batch_id: Mapped[UUID] = mapped_column(primary_key=True)
    actor_id: Mapped[UUID] = mapped_column(fk("principals.principal_id"))
    operation: Mapped[str] = mapped_column(Text)
    scope_key: Mapped[str] = mapped_column(Text)
    request_key: Mapped[str] = mapped_column(Text)
    payload_digest: Mapped[bytes]
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("clock_timestamp()"))
    state: Mapped[str] = mapped_column(Text)


class Occurrence(Base):
    __tablename__ = "occurrences"
    occurrence_id: Mapped[UUID] = mapped_column(primary_key=True)
    batch_id: Mapped[UUID] = mapped_column(fk("asset_upload_batches.batch_id"))
    ordinal: Mapped[int] = mapped_column(BigInteger)
    asset_id: Mapped[UUID | None] = mapped_column(fk("assets.asset_id"))
    doc_id: Mapped[UUID | None] = mapped_column(fk("kb_documents.kb_document_id"))
    receipt_digest: Mapped[bytes]
    state: Mapped[str] = mapped_column(Text)


class Pin(Base):
    __tablename__ = "pins"
    __table_args__ = (object_fk(),)
    pin_id: Mapped[UUID] = mapped_column(primary_key=True)
    asset_id: Mapped[UUID | None] = mapped_column(fk("assets.asset_id"))
    doc_id: Mapped[UUID | None] = mapped_column(fk("kb_documents.kb_document_id"))
    run_id: Mapped[UUID | None]
    version_id: Mapped[UUID | None]
    artifact_id: Mapped[UUID | None]
    index_id: Mapped[UUID | None]
    reader_id: Mapped[UUID | None] = mapped_column(fk("principals.principal_id"))
    object_id: Mapped[UUID]
    generation: Mapped[int] = mapped_column(BigInteger)
    purpose: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Cleanup(Revision, Base):
    __tablename__ = "cleanups"
    __table_args__ = (object_fk(),)
    cleanup_id: Mapped[UUID] = mapped_column(primary_key=True)
    object_id: Mapped[UUID]
    generation: Mapped[int] = mapped_column(BigInteger)
    phase: Mapped[str] = mapped_column(Text)
    marked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    not_before: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    executor_id: Mapped[UUID | None] = mapped_column(fk("principals.principal_id"))
    execution_id: Mapped[UUID | None]
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    retry_count: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)
    proof: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class DeletionRecord(Base):
    __tablename__ = "deletion_records"
    __table_args__ = {"implicit_returning": False}
    deletion_id: Mapped[UUID] = mapped_column(primary_key=True)
    actor_id: Mapped[UUID] = mapped_column(fk("principals.principal_id"))
    asset_id: Mapped[UUID | None] = mapped_column(fk("assets.asset_id"))
    doc_id: Mapped[UUID | None] = mapped_column(fk("kb_documents.kb_document_id"))
    kb_id: Mapped[UUID | None] = mapped_column(fk("v5_knowledge_bases.kb_id"))
    permanent: Mapped[bool]
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("clock_timestamp()"))
    state: Mapped[str] = mapped_column(Text)

"""Knowledge resources. 0020 owns partial keys, checks and future-pointer guards."""
from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, Index, Text, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.assets import Revision, fk
from app.models.business import Base


class KnowledgeBase(Revision, Base):
    __tablename__ = "v5_knowledge_bases"
    __table_args__ = (
        Index("uq_v5_kb_active", "owner_id", "slug", unique=True, postgresql_where=text("state='active'")),
        Index("ix_v5_kb_state", "state", "owner_id"),
    )
    kb_id: Mapped[UUID] = mapped_column(primary_key=True)
    owner_id: Mapped[UUID] = mapped_column(fk("principals.principal_id"))
    slug: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text, server_default=text("''"))
    description: Mapped[str | None] = mapped_column(Text)
    visibility: Mapped[str] = mapped_column(Text, server_default=text("'private'"))
    confidential: Mapped[bool] = mapped_column(server_default=text("true"))
    state: Mapped[str] = mapped_column(Text)
    policy_epoch: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    settings: Mapped[dict] = mapped_column(JSONB)
    config_rev: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    active_generation: Mapped[int | None] = mapped_column(BigInteger)
    binding_rev: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=text("clock_timestamp()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=text("clock_timestamp()")
    )


class KBDocument(Revision, Base):
    __tablename__ = "kb_documents"
    __table_args__ = (
        UniqueConstraint("kb_id", "kb_document_id"),
        UniqueConstraint("kb_document_id", "content_id"),
        Index("ix_doc_listing", "kb_id", "state", "name"),
        Index("ix_doc_content", "kb_id", "content_id"),
    )
    kb_document_id: Mapped[UUID] = mapped_column(primary_key=True)
    kb_id: Mapped[UUID] = mapped_column(fk("v5_knowledge_bases.kb_id"))
    content_id: Mapped[UUID] = mapped_column(fk("contents.content_id"))
    creator_id: Mapped[UUID] = mapped_column(fk("principals.principal_id"))
    name: Mapped[str] = mapped_column(Text)
    confidential: Mapped[bool] = mapped_column(server_default=text("true"))
    state: Mapped[str] = mapped_column(Text)
    overrides: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    metadata_json: Mapped[dict] = mapped_column("metadata", JSONB)
    metadata_rev: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    policy_epoch: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    publish_generation: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    target_run_id: Mapped[UUID | None]
    display_version_id: Mapped[UUID | None]
    retrieval_version_id: Mapped[UUID | None]
    candidate_version_id: Mapped[UUID | None]


class Grant(Revision, Base):
    __tablename__ = "resource_grants"
    grant_id: Mapped[UUID] = mapped_column(primary_key=True)
    grantee_id: Mapped[UUID] = mapped_column(fk("principals.principal_id"))
    kb_id: Mapped[UUID | None] = mapped_column(fk("v5_knowledge_bases.kb_id"))
    doc_id: Mapped[UUID | None] = mapped_column(fk("kb_documents.kb_document_id"))
    asset_id: Mapped[UUID | None] = mapped_column(fk("assets.asset_id"))
    action: Mapped[str] = mapped_column(Text)
    effect: Mapped[str] = mapped_column(Text)
    expiry: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

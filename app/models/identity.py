"""Identity mappings. PostgreSQL domains, ACLs and checks are installed by 0018."""
from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Text, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.business import Base
from app.models.assets import Asset, fk
from app.models.knowledge import Grant, KBDocument, KnowledgeBase


def principal_fk():
    return ForeignKey("principals.principal_id", ondelete="RESTRICT", onupdate="RESTRICT")


class Principal(Base):
    __tablename__ = "principals"
    __table_args__ = (UniqueConstraint("issuer", "subject"), Index("ix_principals_status_kind", "status", "kind"))
    principal_id: Mapped[UUID] = mapped_column(primary_key=True)
    issuer: Mapped[str] = mapped_column(Text)
    subject: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    auth_epoch: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))


class UserAccount(Base):
    __tablename__ = "user_accounts"
    __table_args__ = (Index("ix_user_accounts_role_status", "role", "status"),)
    user_id: Mapped[UUID] = mapped_column(principal_fk(), primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    can_view_confidential: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("clock_timestamp()"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("clock_timestamp()"))
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LocalCredential(Base):
    __tablename__ = "local_credentials"
    user_id: Mapped[UUID] = mapped_column(principal_fk(), primary_key=True)
    password_hash: Mapped[bytes]


class IdentitySession(Base):
    __tablename__ = "identity_sessions"
    __table_args__ = (Index("ix_identity_sessions_user_id", "user_id"),
                      Index("ix_identity_sessions_expiry", "expiry"))
    session_id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[UUID] = mapped_column(principal_fk())
    token_digest: Mapped[bytes] = mapped_column(unique=True)
    epoch: Mapped[int] = mapped_column(BigInteger)
    expiry: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IdentityAuditEvent(Base):
    __tablename__ = "identity_audit_events"
    __table_args__ = (Index("ix_identity_audit_actor_time", "actor_id", "occurred_at"),
                      {"implicit_returning": False})
    event_id: Mapped[UUID] = mapped_column(primary_key=True)
    actor_id: Mapped[UUID] = mapped_column(principal_fk())
    target_user_id: Mapped[UUID | None] = mapped_column(principal_fk())
    grant_id: Mapped[UUID | None] = mapped_column(fk(Grant.grant_id))
    doc_id: Mapped[UUID | None] = mapped_column(fk(KBDocument.kb_document_id))
    asset_id: Mapped[UUID | None] = mapped_column(
        ForeignKey(Asset.asset_id, ondelete="RESTRICT", onupdate="RESTRICT"), index=True)
    kb_id: Mapped[UUID | None] = mapped_column(fk(KnowledgeBase.kb_id))
    action: Mapped[str] = mapped_column(Text)
    outcome: Mapped[str] = mapped_column(Text)
    details: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("clock_timestamp()"))

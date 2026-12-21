"""Persist an independent knowledge-base reranker and staged rebuild intent."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID


revision = "20261130_0012"
down_revision = "20261130_0011"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "knowledge_base_reranker_bindings",
        sa.Column("kb_id", UUID(), sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("model_id", UUID(), sa.ForeignKey("model_registry.id", ondelete="RESTRICT")),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("version > 0", name="ck_kb_reranker_version"),
        sa.CheckConstraint("source IN ('default','selection','settings','rebuild')", name="ck_kb_reranker_source"),
    )
    op.add_column("knowledge_base_embedding_rebuilds", sa.Column("retrieval_plan", JSONB()))


def downgrade():
    raise RuntimeError("Knowledge base retrieval preferences must be preserved")

"""Persist knowledge-base embedding bindings and durable rebuilds."""
import json

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.core.config import get_settings
from app.services.model_registry import select_model
from app.services.vector_index_jobs import LEGACY_MODEL, collection_for_snapshot


revision = "20261130_0006"
down_revision = "20261124_0005"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "knowledge_base_embedding_configs",
        sa.Column("kb_id", postgresql.UUID(), sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("config", postgresql.JSONB(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "knowledge_base_embedding_rebuilds",
        sa.Column("id", postgresql.UUID(), primary_key=True),
        sa.Column("kb_id", postgresql.UUID(), sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("source_fingerprint", sa.String(64), nullable=False),
        sa.Column("config", postgresql.JSONB(), nullable=False),
        sa.Column("targets", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("completed_chunks", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_chunks", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(100)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('queued','running','completed','failed')", name="ck_kb_rebuild_status"),
        sa.CheckConstraint("completed_chunks >= 0 AND total_chunks >= completed_chunks", name="ck_kb_rebuild_progress"),
    )
    op.create_index("uq_kb_embedding_rebuild_pending", "knowledge_base_embedding_rebuilds", ["kb_id"],
                    unique=True, postgresql_where=sa.text("status IN ('queued','running')"))
    op.create_index("ix_kb_embedding_rebuild_created", "knowledge_base_embedding_rebuilds", ["kb_id", "created_at"])

    # Normalize known legacy index rows without touching Milvus or changing their scopes.
    legacy = select_model(get_settings(), "embedding", "local", LEGACY_MODEL,
                          historical_projection=True).snapshot()
    op.execute(sa.text("""
        INSERT INTO vector_index_model_configs (index_id, vector_scope_id, config)
        SELECT id, id, CAST(:snapshot AS jsonb) FROM knowledge_base_vector_indexes
        WHERE status='ready' AND embedding_model=:model AND embedding_dim=:dim AND collection_name=:collection
        ON CONFLICT (index_id) DO NOTHING
    """).bindparams(snapshot=json.dumps(legacy), model=legacy["model"], dim=legacy["dimension"],
                    collection=collection_for_snapshot(legacy)))
    op.execute("""
        DO $migration$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM knowledge_base_vector_indexes x
                JOIN knowledge_base_documents d ON d.kb_id=x.knowledge_base_id AND d.document_id=x.document_id
                LEFT JOIN vector_index_model_configs c ON c.index_id=x.id
                WHERE x.status='ready'
                GROUP BY x.knowledge_base_id
                HAVING bool_or(c.config->>'fingerprint' IS NULL)
                    OR count(DISTINCT c.config->>'fingerprint') <> 1
            ) THEN
                RAISE EXCEPTION 'Existing knowledge base indexes have mixed or unknown embedding configurations';
            END IF;
        END; $migration$
    """)
    op.execute("""
        INSERT INTO knowledge_base_embedding_configs (kb_id, config)
        SELECT DISTINCT ON (x.knowledge_base_id) x.knowledge_base_id, c.config
        FROM knowledge_base_vector_indexes x
        JOIN vector_index_model_configs c ON c.index_id=x.id
        JOIN knowledge_base_documents d ON d.kb_id=x.knowledge_base_id AND d.document_id=x.document_id
        WHERE x.status='ready'
        ORDER BY x.knowledge_base_id, x.id
    """)
    op.execute("""
        INSERT INTO knowledge_base_embedding_configs (kb_id, config)
        SELECT DISTINCT ON (x.knowledge_base_id) x.knowledge_base_id, c.config
        FROM knowledge_base_vector_indexes x
        JOIN vector_index_model_configs c ON c.index_id=x.id
        JOIN (
            SELECT all_indexes.knowledge_base_id
            FROM knowledge_base_vector_indexes all_indexes
            LEFT JOIN vector_index_model_configs saved ON saved.index_id=all_indexes.id
            WHERE all_indexes.status='ready'
            GROUP BY all_indexes.knowledge_base_id
            HAVING bool_and(saved.config->>'fingerprint' IS NOT NULL)
                AND count(DISTINCT saved.config->>'fingerprint') = 1
        ) consistent ON consistent.knowledge_base_id=x.knowledge_base_id
        WHERE x.status='ready'
        ORDER BY x.knowledge_base_id, x.id
        ON CONFLICT (kb_id) DO NOTHING
    """)


def downgrade():
    raise RuntimeError("Knowledge base embedding bindings and rebuild history must be preserved")

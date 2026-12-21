"""P5-02b: one Milvus index per knowledge base + exact SourceFile.

Revision ID: 20261124_0004
Revises: 20261124_0003
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '20261124_0004'
down_revision = '20261124_0003'
branch_labels = None
depends_on = None
UUID = postgresql.UUID(as_uuid=True)


def upgrade():
    op.create_table(
        'knowledge_base_vector_indexes',
        sa.Column('id', UUID, primary_key=True, nullable=False),
        sa.Column('knowledge_base_id', UUID, nullable=False),
        sa.Column('source_file_id', UUID, nullable=False),
        sa.Column('document_id', UUID, nullable=False),
        sa.Column('chunk_build_id', UUID, nullable=False),
        sa.Column('collection_name', sa.String(100), nullable=False),
        sa.Column('embedding_model', sa.String(200), nullable=False),
        sa.Column('embedding_dim', sa.Integer(), nullable=False),
        sa.Column('chunk_count', sa.Integer(), nullable=False),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('indexed_at', sa.DateTime(timezone=True)),
        sa.Column('last_error_code', sa.String(100)),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['knowledge_base_id'], ['knowledge_bases.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['source_file_id'], ['source_files.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['chunk_build_id'], ['chunk_builds.id'], ondelete='RESTRICT'),
        sa.UniqueConstraint('knowledge_base_id', 'source_file_id', name='uq_kb_vector_index_pdf'),
        sa.CheckConstraint("status IN ('building','ready','failed')", name='ck_kb_vector_indexes_status'),
        sa.CheckConstraint('embedding_dim > 0 AND embedding_dim <= 65536', name='ck_kb_vector_indexes_dim'),
        sa.CheckConstraint('chunk_count >= 1', name='ck_kb_vector_indexes_count'),
    )
    op.create_index('ix_kb_vector_indexes_kb_status', 'knowledge_base_vector_indexes', ['knowledge_base_id', 'status'])


def downgrade():
    raise RuntimeError('P5-02b vector index records are persistent; destructive downgrade disabled')

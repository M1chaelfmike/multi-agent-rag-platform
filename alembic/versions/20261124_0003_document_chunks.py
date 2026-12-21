"""P5-01: additive, inert chunk storage. No vector collection or pipeline hook.

Revision ID: 20261124_0003
Revises: 20261124_0002
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '20261124_0003'
down_revision = '20261124_0002'
branch_labels = None
depends_on = None
UUID = postgresql.UUID(as_uuid=True)


def upgrade():
    op.create_table(
        'chunk_builds',
        sa.Column('id', UUID, primary_key=True, nullable=False),
        sa.Column('document_id', UUID, nullable=False),
        sa.Column('processing_run_id', UUID, nullable=False),
        sa.Column('source_artifact_id', UUID, nullable=False),
        sa.Column('markdown_sha256', sa.String(64), nullable=False),
        sa.Column('chunker_version', sa.String(64), nullable=False),
        sa.Column('config_sha256', sa.String(64), nullable=False),
        sa.Column('config_json', postgresql.JSONB(), nullable=False),
        sa.Column('status', sa.String(20), nullable=False),
        sa.Column('chunk_count', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['processing_run_id'], ['processing_runs.id'], ondelete='RESTRICT'),
        sa.ForeignKeyConstraint(['source_artifact_id'], ['document_artifacts.id'], ondelete='RESTRICT'),
        sa.UniqueConstraint('processing_run_id', 'chunker_version', 'config_sha256', name='uq_chunk_build_run_config'),
        sa.CheckConstraint("status = 'completed'", name='chunk_build_status'),
        sa.CheckConstraint('chunk_count >= 0', name='chunk_build_count'),
    )
    op.create_index('ix_chunk_build_document', 'chunk_builds', ['document_id'])
    op.create_table(
        'document_chunks',
        sa.Column('id', UUID, primary_key=True, nullable=False),
        sa.Column('chunk_build_id', UUID, nullable=False),
        sa.Column('chunk_index', sa.Integer(), nullable=False),
        sa.Column('chunk_text', sa.Text(), nullable=False),
        sa.Column('content_sha256', sa.String(64), nullable=False),
        sa.Column('heading_path', postgresql.JSONB(), nullable=False),
        sa.Column('block_kinds', postgresql.JSONB(), nullable=False),
        sa.Column('source_start_line', sa.Integer(), nullable=False),
        sa.Column('source_end_line', sa.Integer(), nullable=False),
        sa.Column('is_oversized', sa.Boolean(), nullable=False),
        sa.Column('char_count', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['chunk_build_id'], ['chunk_builds.id'], ondelete='RESTRICT'),
        sa.UniqueConstraint('chunk_build_id', 'chunk_index', name='uq_document_chunks_build_index'),
        sa.CheckConstraint('chunk_index >= 0', name='chunk_index_nonnegative'),
        sa.CheckConstraint('source_start_line >= 1 AND source_end_line >= source_start_line', name='chunk_line_range'),
        sa.CheckConstraint('char_count > 0', name='chunk_nonempty'),
    )
    op.create_index('ix_document_chunks_build', 'document_chunks', ['chunk_build_id'])


def downgrade():
    raise RuntimeError('P5-01 chunks contain persisted research data; destructive downgrade disabled')

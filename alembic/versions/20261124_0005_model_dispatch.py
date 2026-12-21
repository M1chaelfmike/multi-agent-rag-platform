"""Add immutable processing configuration and durable vector indexing jobs."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = '20261124_0005'
down_revision = '20261124_0004'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'processing_run_model_configs',
        sa.Column('run_id', UUID(), sa.ForeignKey('processing_runs.id', ondelete='RESTRICT'), primary_key=True),
        sa.Column('config', JSONB(), nullable=False),
    )
    op.create_table(
        'vector_index_model_configs',
        sa.Column('index_id', UUID(), sa.ForeignKey('knowledge_base_vector_indexes.id', ondelete='RESTRICT'),
                  primary_key=True),
        sa.Column('vector_scope_id', UUID(), nullable=False, unique=True),
        sa.Column('config', JSONB(), nullable=False),
    )
    op.create_table(
        'vector_index_jobs',
        sa.Column('id', UUID(), primary_key=True),
        sa.Column('kb_id', UUID(), sa.ForeignKey('knowledge_bases.id', ondelete='RESTRICT'), nullable=False),
        sa.Column('source_file_id', UUID(), sa.ForeignKey('source_files.id', ondelete='RESTRICT'), nullable=False),
        sa.Column('run_id', UUID(), sa.ForeignKey('processing_runs.id', ondelete='RESTRICT'), nullable=False),
        sa.Column('chunk_build_id', UUID(), sa.ForeignKey('chunk_builds.id', ondelete='RESTRICT')),
        sa.Column('config', JSONB(), nullable=False),
        sa.Column('replaces_scope_id', UUID()),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('phase', sa.String(32), nullable=False),
        sa.Column('completed_chunks', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('total_chunks', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('error_code', sa.String(100)),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('queued','running','completed','failed')", name='ck_vector_job_status'),
        sa.CheckConstraint('completed_chunks >= 0 AND total_chunks >= completed_chunks', name='ck_vector_job_progress'),
    )
    op.create_index('ix_vector_jobs_queue', 'vector_index_jobs', ['status', 'created_at'])
    op.create_index('uq_vector_jobs_pending_source', 'vector_index_jobs', ['kb_id', 'source_file_id'],
                    unique=True, postgresql_where=sa.text("status IN ('queued','running')"))


def downgrade():
    raise RuntimeError('Model configuration and indexing job records must be preserved')

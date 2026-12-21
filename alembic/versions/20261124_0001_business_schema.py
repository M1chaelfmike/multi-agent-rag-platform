"""P1-02: initial document knowledge-base business schema.

Revision ID: 20261124_0001
Revises:

Nine business tables; no user/ACL, chunk, vector, or indexing tables yet.
Only intended for the dedicated document_rag PostgreSQL database.
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = '20261124_0001'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

UUID = postgresql.UUID(as_uuid=True)
JSONB = postgresql.JSONB()
NOW = sa.text('now()')


def _id():
    return sa.Column('id', UUID, primary_key=True, nullable=False)


def _created():
    return sa.Column('created_at', sa.DateTime(timezone=True), server_default=NOW, nullable=False)


def _updated():
    return sa.Column('updated_at', sa.DateTime(timezone=True), server_default=NOW, nullable=False)


def upgrade() -> None:
    op.create_table(
        'knowledge_bases', _id(),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('settings', JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column('status', sa.String(20), nullable=False, server_default='active'),
        _created(), _updated(),
        sa.CheckConstraint("status IN ('active','archived')", name='status'),
    )
    op.create_table(
        'source_files', _id(),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.Column('size_bytes', sa.BigInteger(), nullable=False),
        sa.Column('mime_type', sa.String(100), nullable=False, server_default='application/pdf'),
        sa.Column('storage_status', sa.String(20), nullable=False, server_default='pending'),
        sa.Column('bucket', sa.String(255), nullable=True),
        sa.Column('object_key', sa.Text(), nullable=True),
        _created(), _updated(),
        sa.UniqueConstraint('sha256', name='uq_source_files_sha256'),
        sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name='sha256_format'),
        sa.CheckConstraint('size_bytes >= 0', name='size_nonnegative'),
        sa.CheckConstraint("storage_status IN ('pending','available','failed')", name='storage_status'),
        sa.CheckConstraint("storage_status <> 'available' OR (bucket IS NOT NULL AND object_key IS NOT NULL)", name='available_object'),
    )
    op.create_table(
        'documents', _id(),
        sa.Column('source_file_id', UUID, nullable=False),
        sa.Column('title', sa.Text(), nullable=True),
        sa.Column('authors', JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column('doi', sa.String(255), nullable=True),
        sa.Column('page_count', sa.Integer(), nullable=True),
        sa.Column('language', sa.String(16), nullable=True),
        sa.Column('document_type', sa.String(40), nullable=False, server_default='paper'),
        sa.Column('metadata', JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        _created(), _updated(),
        sa.ForeignKeyConstraint(['source_file_id'], ['source_files.id'], ondelete='RESTRICT', name='fk_documents_source_file_id_source_files'),
        sa.UniqueConstraint('source_file_id', name='uq_documents_source_file_id'),
        sa.CheckConstraint('page_count IS NULL OR page_count > 0', name='page_count_positive'),
    )
    op.create_table(
        'knowledge_base_documents',
        sa.Column('kb_id', UUID, nullable=False),
        sa.Column('document_id', UUID, nullable=False),
        sa.Column('added_at', sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.PrimaryKeyConstraint('kb_id', 'document_id', name='pk_knowledge_base_documents'),
        sa.ForeignKeyConstraint(['kb_id'], ['knowledge_bases.id'], ondelete='CASCADE', name='fk_knowledge_base_documents_kb_id_knowledge_bases'),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='RESTRICT', name='fk_knowledge_base_documents_document_id_documents'),
    )
    op.create_index('ix_kb_documents_document_id', 'knowledge_base_documents', ['document_id'])
    op.create_table(
        'upload_batches', _id(),
        sa.Column('status', sa.String(24), nullable=False, server_default='queued'),
        sa.Column('total_documents', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('completed_documents', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('failed_documents', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('idempotency_key', sa.String(128), nullable=True),
        _created(), _updated(),
        sa.UniqueConstraint('idempotency_key', name='uq_upload_batches_idempotency_key'),
        sa.CheckConstraint('total_documents >= 0 AND completed_documents >= 0 AND failed_documents >= 0', name='nonnegative_counts'),
        sa.CheckConstraint('completed_documents + failed_documents <= total_documents', name='count_bounds'),
    )
    op.create_table(
        'batch_documents', _id(),
        sa.Column('batch_id', UUID, nullable=False),
        sa.Column('document_id', UUID, nullable=False),
        sa.Column('original_filename', sa.Text(), nullable=False),
        sa.Column('position', sa.Integer(), nullable=False),
        sa.Column('status', sa.String(24), nullable=False, server_default='queued'),
        _created(),
        sa.ForeignKeyConstraint(['batch_id'], ['upload_batches.id'], ondelete='RESTRICT', name='fk_batch_documents_batch_id_upload_batches'),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='RESTRICT', name='fk_batch_documents_document_id_documents'),
        sa.UniqueConstraint('batch_id', 'position', name='uq_batch_documents_position'),
        sa.CheckConstraint('position >= 0', name='position_nonnegative'),
    )
    op.create_index('ix_batch_documents_document_id', 'batch_documents', ['document_id'])
    op.create_table(
        'processing_runs', _id(),
        sa.Column('document_id', UUID, nullable=False),
        sa.Column('processing_fingerprint', sa.String(64), nullable=False),
        sa.Column('pipeline_version', sa.String(64), nullable=False),
        sa.Column('status', sa.String(24), nullable=False, server_default='queued'),
        sa.Column('quality_status', sa.String(24), nullable=True),
        sa.Column('reuse_eligible', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        _created(), _updated(),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='RESTRICT', name='fk_processing_runs_document_id_documents'),
        sa.CheckConstraint("status IN ('queued','running','completed','failed','interrupted','cancelled')", name='status'),
        sa.CheckConstraint("quality_status IS NULL OR quality_status IN ('passed','needs_review','failed')", name='quality_status'),
        sa.CheckConstraint("reuse_eligible = false OR status = 'completed'", name='eligible_completed'),
    )
    op.create_index('ix_processing_runs_doc_fp_status', 'processing_runs', ['document_id', 'processing_fingerprint', 'status'])
    op.create_index('uq_processing_runs_active_doc_fp', 'processing_runs', ['document_id', 'processing_fingerprint'], unique=True,
                    postgresql_where=sa.text("status IN ('queued','running')"))
    op.create_table(
        'processing_stage_runs', _id(),
        sa.Column('processing_run_id', UUID, nullable=False),
        sa.Column('stage_name', sa.String(64), nullable=False),
        sa.Column('attempt', sa.Integer(), nullable=False),
        sa.Column('status', sa.String(24), nullable=False),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        _created(),
        sa.ForeignKeyConstraint(['processing_run_id'], ['processing_runs.id'], ondelete='RESTRICT', name='fk_processing_stage_runs_processing_run_id_processing_runs'),
        sa.UniqueConstraint('processing_run_id', 'stage_name', 'attempt', name='uq_stage_run_attempt'),
        sa.CheckConstraint('attempt >= 1', name='attempt_positive'),
        sa.CheckConstraint("status IN ('queued','running','completed','failed','skipped','interrupted')", name='status'),
    )
    op.create_table(
        'document_artifacts', _id(),
        sa.Column('document_id', UUID, nullable=False),
        sa.Column('processing_run_id', UUID, nullable=True),
        sa.Column('artifact_type', sa.String(64), nullable=False),
        sa.Column('bucket', sa.String(255), nullable=False),
        sa.Column('object_key', sa.Text(), nullable=False),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.Column('size_bytes', sa.BigInteger(), nullable=False),
        sa.Column('content_type', sa.String(128), nullable=True),
        sa.Column('schema_version', sa.String(64), nullable=True),
        sa.Column('status', sa.String(20), nullable=False, server_default='pending'),
        _created(),
        sa.Column('verified_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='RESTRICT', name='fk_document_artifacts_document_id_documents'),
        sa.ForeignKeyConstraint(['processing_run_id'], ['processing_runs.id'], ondelete='RESTRICT', name='fk_document_artifacts_processing_run_id_processing_runs'),
        sa.UniqueConstraint('bucket', 'object_key', name='uq_artifacts_object'),
        sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name='sha256_format'),
        sa.CheckConstraint('size_bytes >= 0', name='size_nonnegative'),
        sa.CheckConstraint("status IN ('pending','available','failed')", name='status'),
    )
    op.create_index('ix_artifacts_document_run', 'document_artifacts', ['document_id', 'processing_run_id'])


def downgrade() -> None:
    # Shared infrastructure. Never silently drop historical document records.
    raise RuntimeError('Destructive downgrade disabled for P1-02; use an explicit reviewed backup/rollback plan')

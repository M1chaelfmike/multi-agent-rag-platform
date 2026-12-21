"""P3-01: processing job leases / retries, additive migration only.

Revision ID: 20261124_0002
Revises: 20261124_0001
"""
from alembic import op
import sqlalchemy as sa

revision = '20261124_0002'
down_revision = '20261124_0001'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('processing_runs', sa.Column('worker_id', sa.String(128), nullable=True))
    op.add_column('processing_runs', sa.Column('lease_token', sa.UUID(), nullable=True))
    op.add_column('processing_runs', sa.Column('heartbeat_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('processing_runs', sa.Column('lease_expires_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('processing_runs', sa.Column('next_retry_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('processing_runs', sa.Column('attempt_count', sa.Integer(), server_default=sa.text('0'), nullable=False))
    op.add_column('processing_runs', sa.Column('max_attempts', sa.Integer(), server_default=sa.text('3'), nullable=False))
    op.create_check_constraint('attempt_count_nonnegative', 'processing_runs', 'attempt_count >= 0')
    op.create_check_constraint('max_attempts_positive', 'processing_runs', 'max_attempts >= 1')
    op.create_check_constraint('attempt_bounds', 'processing_runs', 'attempt_count <= max_attempts')
    op.create_index('ix_processing_runs_claim_ready', 'processing_runs', ['status','next_retry_at'],
                    postgresql_where=sa.text("status = 'queued'"))
    op.create_index('ix_processing_runs_lease_expiry', 'processing_runs', ['status','lease_expires_at'],
                    postgresql_where=sa.text("status = 'running'"))


def downgrade():
    raise RuntimeError('P3-01 downgrade is intentionally disabled; preserve job history and lease metadata')

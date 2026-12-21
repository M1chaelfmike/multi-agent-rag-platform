"""Persist the upload's opt-in indexing intent across Worker restarts."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "20261130_0007"
down_revision = "20261130_0006"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "auto_index_requests",
        sa.Column("kb_id", UUID(), sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("run_id", UUID(), sa.ForeignKey("processing_runs.id", ondelete="RESTRICT"), primary_key=True),
        sa.Column("job_id", UUID(), sa.ForeignKey("vector_index_jobs.id", ondelete="SET NULL")),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("phase", sa.String(32)),
        sa.Column("reason", sa.String(100)),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('pending','waiting','linked','ready','failed','cancelled')",
                           name="ck_auto_index_request_status"),
    )
    op.create_index("ix_auto_index_due", "auto_index_requests", ["next_attempt_at", "created_at"],
                    postgresql_where=sa.text("status IN ('pending','waiting')"))
    op.create_index("ix_auto_index_run", "auto_index_requests", ["run_id"])
    op.create_index("ix_auto_index_job", "auto_index_requests", ["job_id"])


def downgrade():
    raise RuntimeError("Auto-index task history must be preserved")

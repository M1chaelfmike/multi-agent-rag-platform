"""S7.8 completion. Attach document update jobs to the existing worker lease."""

from alembic import op


revision = "20261215_0031"
down_revision = "20261215_0030"
branch_labels = None
depends_on = None


DDL = (
    "ALTER TABLE v5_document_update_jobs ADD COLUMN worker_id uuid REFERENCES principals(principal_id) ON DELETE RESTRICT",
    "ALTER TABLE v5_document_update_jobs ADD COLUMN lease_token uuid",
    "ALTER TABLE v5_document_update_jobs ADD COLUMN heartbeat_at timestamptz",
    "ALTER TABLE v5_document_update_jobs ADD COLUMN lease_expires_at timestamptz",
    "ALTER TABLE v5_document_update_jobs ADD COLUMN attempt_count integer NOT NULL DEFAULT 0 CHECK(attempt_count>=0)",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT ck_s78_update_lease_shape CHECK(
         state NOT IN ('running') OR
         (worker_id IS NOT NULL AND lease_token IS NOT NULL
          AND heartbeat_at IS NOT NULL AND lease_expires_at IS NOT NULL
          AND lease_expires_at>heartbeat_at)
       )""",
    """CREATE INDEX ix_s78_update_job_claim
       ON v5_document_update_jobs(state,lease_expires_at,created_at)""",
    """GRANT UPDATE(worker_id,lease_token,heartbeat_at,lease_expires_at,attempt_count)
       ON v5_document_update_jobs TO cdp_v5_app""",
)


def upgrade():
    for statement in DDL:
        op.execute(statement)


def downgrade():
    raise RuntimeError("S7.8 worker leases are forward-only.")

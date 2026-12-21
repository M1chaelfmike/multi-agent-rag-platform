"""Permit the document Worker to verify Markdown parents and pending cleanups."""
from alembic import op

from app.db.worker_acl_0039 import EVIDENCE

revision = "20261218_0039"
down_revision = "20261218_0038"
branch_labels = depends_on = None


def upgrade():
    for table, columns in EVIDENCE.items():
        op.execute(f"GRANT SELECT ({', '.join(columns)}) ON public.{table} TO cdp_v5_worker")


def downgrade():
    raise RuntimeError("Worker permissions are forward-only")

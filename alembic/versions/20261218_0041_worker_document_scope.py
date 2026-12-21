"""Allow the binding trigger to check document scope as the Worker."""
from alembic import op

revision = "20261218_0041"
down_revision = "20261218_0040"
branch_labels = depends_on = None


def upgrade():
    op.execute("GRANT EXECUTE ON FUNCTION public.s78_document_scope(uuid,uuid) TO cdp_v5_worker")


def downgrade():
    raise RuntimeError("Worker permissions are forward-only")

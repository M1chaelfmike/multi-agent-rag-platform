"""Allow TX7 to change document confidentiality. No new grant or audit columns."""
from alembic import op

revision = "20261213_0021"
down_revision = "20261213_0020"
branch_labels = depends_on = None


def upgrade():
    op.execute("GRANT UPDATE (confidential) ON public.kb_documents TO cdp_v5_app")


def downgrade():
    raise RuntimeError("Policy changes require a verified recovery plan")

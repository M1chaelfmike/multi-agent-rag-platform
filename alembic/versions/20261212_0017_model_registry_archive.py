"""Preserve deleted registry identities and their audit evidence outside the live directory."""
from alembic import op

revision = "20261212_0017"
down_revision = "20261211_0016"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""CREATE TABLE model_registry_archive (
        model_id uuid PRIMARY KEY,
        snapshot jsonb NOT NULL
    )""")


def downgrade():
    raise RuntimeError("Restore a verified pre-deletion backup; archived model identities cannot be silently resurrected.")

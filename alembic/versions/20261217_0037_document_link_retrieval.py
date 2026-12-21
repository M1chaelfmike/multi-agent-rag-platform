"""Add per-document retrieval enablement to knowledge-base links."""
from alembic import op


revision = "20261217_0037"
down_revision = "20261217_0036"
branch_labels = None
depends_on = None


DDL = (
    "ALTER TABLE v5_document_kb_links "
    "ADD COLUMN retrieval_enabled boolean NOT NULL DEFAULT true",
    "GRANT UPDATE(retrieval_enabled) ON v5_document_kb_links TO cdp_v5_app",
)


def upgrade() -> None:
    for statement in DDL:
        op.execute(statement)


def downgrade() -> None:
    raise RuntimeError("Document retrieval controls are forward-only")

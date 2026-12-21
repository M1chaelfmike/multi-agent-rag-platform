"""Retain retired index registrations for read-only storage reconciliation."""
from alembic import op

revision = "20261130_0008"
down_revision = "20261130_0007"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_constraint("ck_kb_vector_indexes_status", "knowledge_base_vector_indexes", type_="check")
    op.create_check_constraint("ck_kb_vector_indexes_status", "knowledge_base_vector_indexes",
                               "status IN ('building','ready','failed','retired')")


def downgrade():
    raise RuntimeError("Retired index registrations must be preserved")

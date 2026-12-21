"""Persist measured timings without changing historical job configurations."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261130_0010"
down_revision = "20261130_0009"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("vector_index_jobs", sa.Column("timings_ms", JSONB(), nullable=True))


def downgrade():
    raise RuntimeError("Measured index job durations must be preserved")

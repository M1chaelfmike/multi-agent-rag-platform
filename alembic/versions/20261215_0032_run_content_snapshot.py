"""S7.8 completion. Keep each run bound to its immutable source content version."""

from alembic import op


revision = "20261215_0032"
down_revision = "20261215_0031"
branch_labels = None
depends_on = None


def upgrade():
    op.execute(
        "ALTER TABLE v5_runs DROP CONSTRAINT v5_runs_doc_id_content_id_fkey"
    )
    op.execute(
        "ALTER TABLE v5_runs ADD CONSTRAINT fk_s78_run_content "
        "FOREIGN KEY(content_id) REFERENCES contents(content_id) "
        "ON DELETE RESTRICT"
    )


def downgrade():
    raise RuntimeError("S7.8 run source snapshot lineage is forward-only.")

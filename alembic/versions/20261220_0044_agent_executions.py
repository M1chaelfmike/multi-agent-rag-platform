"""Allow concurrent specialists. Keep the per-role ordinal unique and fixed nodes serial."""
from alembic import op

revision = "20261220_0044"
down_revision = "20261219_0043"
branch_labels = depends_on = None


def upgrade():
    for statement in DDL.split(";"):
        op.execute(statement)


DDL = """
ALTER TABLE v5_workflow_node_executions
    DROP CONSTRAINT v5_workflow_node_executions_round_no_check,
    ADD CONSTRAINT ck_workflow_role_execution CHECK (
        round_no BETWEEN 1 AND CASE
            WHEN node_key = 'orchestrator' THEN 5
            WHEN node_key IN ('research','analysis') THEN 8
            ELSE 4 END
    );
DROP INDEX ix_workflow_active_node;
CREATE UNIQUE INDEX ix_workflow_active_node ON v5_workflow_node_executions(run_id)
    WHERE status='running' AND node_key NOT IN ('research','analysis')
"""


def downgrade():
    raise RuntimeError("Concurrent workflow history requires a verified restore")

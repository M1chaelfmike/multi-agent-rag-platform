"""Scope model bindings to a workflow version, configuration scheme and slot."""
from alembic import op

revision = "20261210_0014"
down_revision = "20261210_0013"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        ALTER TABLE agent_node_model_profiles
        ADD COLUMN graph_version varchar(100) NOT NULL DEFAULT 'legacy',
        ADD COLUMN profile_key varchar(100) NOT NULL DEFAULT 'default',
        ADD COLUMN binding_key varchar(100) NOT NULL DEFAULT 'primary',
        DROP CONSTRAINT agent_node_model_profiles_graph_key_node_key_key,
        ADD CONSTRAINT uq_workflow_model_binding
            UNIQUE (graph_key,graph_version,profile_key,node_key,binding_key)
    """)


def downgrade():
    raise RuntimeError("Restore a verified 0013 backup for schema rollback.")

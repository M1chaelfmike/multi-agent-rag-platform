"""User-level confidential content view permission and audit state details."""
from alembic import op

revision = "20261215_0029"
down_revision = "20261215_0028"
branch_labels = None
depends_on = None


DDL = (
    "ALTER TABLE user_accounts ADD COLUMN can_view_confidential boolean NOT NULL DEFAULT false",
    "ALTER TABLE identity_audit_events ADD COLUMN details jsonb",
    """ALTER TABLE identity_audit_events ADD CONSTRAINT ck_identity_audit_events_details
       CHECK (details IS NULL OR jsonb_typeof(details)='object')""",
    "GRANT UPDATE (can_view_confidential) ON user_accounts TO cdp_v5_app",
)


def upgrade():
    for statement in DDL:
        op.execute(statement)


def downgrade():
    op.execute("REVOKE UPDATE (can_view_confidential) ON user_accounts FROM cdp_v5_app")
    op.execute("ALTER TABLE identity_audit_events DROP COLUMN details")
    op.execute("ALTER TABLE user_accounts DROP COLUMN can_view_confidential")

"""User accounts, administrator roles, lifecycle guards and targeted audit."""
from alembic import op

revision = "20261215_0026"
down_revision = "20261215_0025"
branch_labels = None
depends_on = None


DDL = (
    """CREATE TABLE user_accounts (
        user_id uuid PRIMARY KEY
            REFERENCES principals(principal_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        name text NOT NULL CHECK (char_length(btrim(name)) BETWEEN 1 AND 120),
        role text NOT NULL CHECK (role IN ('USER','ADMIN','SUPER_ADMIN')),
        status text NOT NULL CHECK (status IN ('ACTIVE','DISABLED','DELETED')),
        created_at timestamptz NOT NULL DEFAULT clock_timestamp() CHECK (isfinite(created_at)),
        updated_at timestamptz NOT NULL DEFAULT clock_timestamp() CHECK (isfinite(updated_at)),
        last_login_at timestamptz CHECK (last_login_at IS NULL OR isfinite(last_login_at))
    )""",
    "CREATE UNIQUE INDEX uq_user_accounts_single_super_admin "
    "ON user_accounts(role) WHERE role='SUPER_ADMIN'",
    "CREATE INDEX ix_user_accounts_role_status ON user_accounts(role,status)",
    "ALTER TABLE identity_audit_events ADD COLUMN target_user_id uuid "
    "REFERENCES principals(principal_id) ON DELETE RESTRICT ON UPDATE RESTRICT",
    "CREATE INDEX ix_identity_audit_target_time ON identity_audit_events(target_user_id,occurred_at)",
    """INSERT INTO user_accounts(user_id,name,role,status)
       SELECT principal_id,left(btrim(subject),120),'USER',
              CASE WHEN status='active' THEN 'ACTIVE' ELSE 'DISABLED' END
       FROM principals
       WHERE issuer='local' AND kind='user'""",
    """CREATE FUNCTION user_account_lifecycle_guard() RETURNS trigger
       LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
       BEGIN
           IF TG_OP='INSERT' THEN
               IF NEW.role='SUPER_ADMIN' AND NEW.status<>'ACTIVE' THEN
                   RAISE EXCEPTION 'Super administrator must be active' USING ERRCODE='23514';
               END IF;
               RETURN NEW;
           END IF;
           IF TG_OP='DELETE' THEN
               RAISE EXCEPTION 'User accounts are retained' USING ERRCODE='23514';
           END IF;
           IF OLD.status='DELETED' THEN
               RAISE EXCEPTION 'Deleted user accounts are immutable' USING ERRCODE='23514';
           END IF;
           IF NEW.user_id IS DISTINCT FROM OLD.user_id THEN
               RAISE EXCEPTION 'User account identity is immutable' USING ERRCODE='23514';
           END IF;
           IF OLD.role<>'SUPER_ADMIN' AND NEW.role='SUPER_ADMIN' THEN
               RAISE EXCEPTION 'Super administrator cannot be promoted' USING ERRCODE='23514';
           END IF;
           IF OLD.role='SUPER_ADMIN' AND
              (NEW.role IS DISTINCT FROM OLD.role OR NEW.status IS DISTINCT FROM OLD.status) THEN
               RAISE EXCEPTION 'Super administrator cannot be demoted, disabled or deleted'
                   USING ERRCODE='23514';
           END IF;
           RETURN NEW;
       END;
       $$""",
    "CREATE TRIGGER user_account_lifecycle_guard BEFORE INSERT OR UPDATE OR DELETE "
    "ON user_accounts FOR EACH ROW EXECUTE FUNCTION user_account_lifecycle_guard()",
    "REVOKE ALL ON FUNCTION user_account_lifecycle_guard() FROM PUBLIC,cdp_v5_app",
)

GRANTS = (
    "GRANT SELECT,INSERT,UPDATE (name,role,status,updated_at,last_login_at) "
    "ON user_accounts TO cdp_v5_app",
)


def upgrade():
    for statement in DDL + GRANTS:
        op.execute(statement)


def downgrade():
    raise RuntimeError(
        "User lifecycle and audit history are retained. Restore a reconciled backup."
    )

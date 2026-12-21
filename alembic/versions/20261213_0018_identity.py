"""Principal, local verifier, short-lived sessions and identity-only TX7 audit."""
from alembic import op

revision = "20261213_0018"
down_revision = "20261212_0017"
branch_labels = None
depends_on = None

DDL = (
    """CREATE TABLE principals (
        principal_id uuid PRIMARY KEY,
        issuer text NOT NULL CHECK (issuer ~ '[^[:space:]]'),
        subject text NOT NULL CHECK (subject ~ '[^[:space:]]'),
        kind text NOT NULL CHECK (kind IN ('user','service')),
        status text NOT NULL CHECK (status IN ('active','disabled')),
        auth_epoch bigint NOT NULL DEFAULT 0 CHECK (auth_epoch >= 0),
        UNIQUE (issuer, subject)
    )""",
    "CREATE INDEX ix_principals_status_kind ON principals(status, kind)",
    """CREATE TABLE local_credentials (
        user_id uuid PRIMARY KEY REFERENCES principals(principal_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        password_hash bytea NOT NULL CHECK (octet_length(password_hash) = 49)
    )""",
    """CREATE TABLE identity_sessions (
        session_id uuid PRIMARY KEY,
        user_id uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        token_digest bytea NOT NULL UNIQUE CHECK (octet_length(token_digest) = 32),
        epoch bigint NOT NULL CHECK (epoch >= 0),
        expiry timestamptz NOT NULL CHECK (isfinite(expiry)),
        revoked_at timestamptz CHECK (isfinite(revoked_at))
    )""",
    "CREATE INDEX ix_identity_sessions_user_id ON identity_sessions(user_id)",
    "CREATE INDEX ix_identity_sessions_expiry ON identity_sessions(expiry)",
    """CREATE TABLE identity_audit_events (
        event_id uuid PRIMARY KEY,
        actor_id uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        grant_id uuid CHECK (grant_id IS NULL),
        doc_id uuid CHECK (doc_id IS NULL),
        asset_id uuid CHECK (asset_id IS NULL),
        kb_id uuid CHECK (kb_id IS NULL),
        action text NOT NULL CHECK (action ~ '[^[:space:]]'),
        outcome text NOT NULL CHECK (outcome IN ('allow','deny','revoke')),
        occurred_at timestamptz NOT NULL DEFAULT clock_timestamp()
    )""",
    "CREATE INDEX ix_identity_audit_actor_time ON identity_audit_events(actor_id, occurred_at)",
)

GRANTS = (
    "GRANT SELECT, INSERT, UPDATE (status, auth_epoch) ON principals TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE (password_hash) ON local_credentials TO cdp_v5_app",
    "GRANT SELECT, INSERT, DELETE, UPDATE (revoked_at) ON identity_sessions TO cdp_v5_app",
    "GRANT INSERT ON identity_audit_events TO cdp_v5_app",
)


def upgrade():
    for statement in DDL + GRANTS:
        op.execute(statement)


def downgrade():
    raise RuntimeError("Restore a verified backup and reconcile revocations before reuse.")

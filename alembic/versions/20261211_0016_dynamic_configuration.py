"""Add deployment-owned dynamic settings and encrypted credentials."""

from alembic import op


revision = "20261211_0016"
down_revision = "20261210_0015"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE dynamic_config_keys (
            key_version smallint PRIMARY KEY CHECK (key_version > 0),
            key_id char(64) NOT NULL UNIQUE,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_dynamic_config_key_version_id UNIQUE (key_version, key_id)
        )
    """)
    op.execute("""
        CREATE TABLE dynamic_configuration (
            config_id varchar(80) PRIMARY KEY,
            namespace varchar(24) NOT NULL CHECK (namespace IN ('infrastructure', 'provider')),
            schema_version integer NOT NULL CHECK (schema_version > 0),
            revision bigint NOT NULL CHECK (revision > 0),
            config jsonb NOT NULL CHECK (jsonb_typeof(config) = 'object'),
            updated_at timestamptz NOT NULL DEFAULT now(),
            updated_by varchar(128) NOT NULL
        )
    """)
    op.execute("""
        CREATE TABLE dynamic_credentials (
            config_id varchar(80) NOT NULL REFERENCES dynamic_configuration(config_id),
            slot varchar(32) NOT NULL,
            credential_id uuid NOT NULL UNIQUE,
            kind varchar(32) NOT NULL,
            scope varchar(512) NOT NULL,
            algorithm varchar(24) NOT NULL CHECK (algorithm = 'AES-256-GCM'),
            key_version smallint NOT NULL,
            key_id char(64) NOT NULL,
            nonce bytea NOT NULL CHECK (octet_length(nonce) = 12),
            ciphertext bytea NOT NULL CHECK (octet_length(ciphertext) BETWEEN 17 AND 16400),
            PRIMARY KEY (config_id, slot),
            UNIQUE (key_id, nonce),
            CONSTRAINT fk_dynamic_credentials_key FOREIGN KEY (key_version, key_id)
                REFERENCES dynamic_config_keys (key_version, key_id)
        )
    """)
    op.execute("""
        CREATE TABLE dynamic_config_events (
            config_id varchar(80) NOT NULL REFERENCES dynamic_configuration(config_id),
            revision bigint NOT NULL CHECK (revision > 0),
            schema_version integer NOT NULL CHECK (schema_version > 0),
            changed_at timestamptz NOT NULL DEFAULT now(),
            actor varchar(128) NOT NULL,
            snapshot jsonb NOT NULL CHECK (jsonb_typeof(snapshot) = 'object'),
            changes jsonb NOT NULL CHECK (jsonb_typeof(changes) = 'object'),
            credential_actions jsonb NOT NULL CHECK (jsonb_typeof(credential_actions) = 'object'),
            restored_from bigint,
            result varchar(12) NOT NULL CHECK (result = 'saved'),
            PRIMARY KEY (config_id, revision),
            CONSTRAINT fk_dynamic_events_restore FOREIGN KEY (config_id, restored_from)
                REFERENCES dynamic_config_events (config_id, revision)
        )
    """)
    op.execute("""
        CREATE FUNCTION reject_dynamic_config_event_change() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'dynamic configuration history is append-only' USING ERRCODE = '55000';
        END
        $$
    """)
    op.execute("""
        CREATE TRIGGER dynamic_config_events_append_only BEFORE UPDATE OR DELETE OR TRUNCATE
        ON dynamic_config_events FOR EACH STATEMENT EXECUTE FUNCTION reject_dynamic_config_event_change()
    """)


def downgrade():
    op.drop_table("dynamic_config_events")
    op.execute("DROP FUNCTION reject_dynamic_config_event_change()")
    op.drop_table("dynamic_credentials")
    op.drop_table("dynamic_configuration")
    op.drop_table("dynamic_config_keys")

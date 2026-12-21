"""Private originals, per-owner assets, receipts and generation protection."""
from alembic import op

revision = "20261213_0019"
down_revision = "20261213_0018"
branch_labels = None
depends_on = None

RESTRICT = "ON DELETE RESTRICT ON UPDATE RESTRICT"
PRINCIPAL = f"REFERENCES principals(principal_id) {RESTRICT}"
ASSET = f"REFERENCES assets(asset_id) {RESTRICT}"
OBJECT = f"FOREIGN KEY(object_id,generation) REFERENCES stored_objects(object_id,generation) {RESTRICT}"
REV = "rev bigint NOT NULL DEFAULT 0 CHECK (rev >= 0)"
HOLDERS = ("asset_id", "doc_id", "run_id", "version_id", "artifact_id", "index_id", "reader_id")

# Closed nullable slots get their RESTRICT FKs when their parent stage lands.
DDL = (
    "CREATE SEQUENCE storage_generation AS bigint NO CYCLE",
    f"""CREATE TABLE stored_objects (
        object_id uuid PRIMARY KEY,
        generation bigint NOT NULL UNIQUE CHECK (generation > 0),
        backend text NOT NULL CHECK (backend IN ('minio','local','milvus','lexical','pg')),
        object_key text NOT NULL CHECK (object_key ~ '[^[:space:]]'),
        object_version text NOT NULL CHECK (object_version ~ '[^[:space:]]'),
        checksum bytea NOT NULL CHECK (octet_length(checksum)=32),
        size bigint NOT NULL CHECK (size >= 0),
        state text NOT NULL CHECK (state IN ('staged','live','marked','deleting','gone')),
        attempt_id uuid CHECK (attempt_id IS NULL), {REV},
        UNIQUE(object_id,generation), UNIQUE(backend,object_key,object_version)
    )""",
    "CREATE INDEX ix_objects_state_generation ON stored_objects(state,generation)",
    "CREATE INDEX ix_objects_attempt ON stored_objects(attempt_id)",
    f"""CREATE TABLE contents (
        content_id uuid PRIMARY KEY,
        domain text NOT NULL CHECK (domain ~ '[^[:space:]]'),
        sha256 bytea NOT NULL CHECK (octet_length(sha256)=32),
        size bigint NOT NULL CHECK (size >= 0),
        object_id uuid NOT NULL UNIQUE,
        generation bigint NOT NULL CHECK (generation > 0),
        state text NOT NULL CHECK (state IN ('staged','verified','marked','deleting','gone')),
        {REV}, UNIQUE(content_id,object_id,generation), {OBJECT}
    )""",
    """CREATE UNIQUE INDEX uq_contents_domain_digest ON contents(domain,sha256)
       WHERE state IN ('verified','marked')""",
    "CREATE INDEX ix_contents_state_digest ON contents(state,sha256)",
    "CREATE INDEX ix_contents_object ON contents(object_id,generation)",
    f"""CREATE TABLE assets (
        asset_id uuid PRIMARY KEY,
        owner_id uuid NOT NULL {PRINCIPAL},
        content_id uuid NOT NULL REFERENCES contents(content_id) {RESTRICT},
        name text NOT NULL CHECK (name ~ '[^[:space:]]'),
        ephemeral boolean NOT NULL DEFAULT false,
        expires_at timestamptz CHECK (isfinite(expires_at)),
        state text NOT NULL CHECK (state IN ('active','expired','revoked')),
        policy_epoch bigint NOT NULL DEFAULT 0 CHECK (policy_epoch >= 0), {REV},
        CHECK (ephemeral = (expires_at IS NOT NULL)), CHECK (state <> 'expired' OR ephemeral)
    )""",
    "CREATE UNIQUE INDEX uq_assets_active ON assets(owner_id,content_id) WHERE state='active'",
    "CREATE INDEX ix_assets_owner_state ON assets(owner_id,state)",
    "CREATE INDEX ix_assets_state_expiry ON assets(state,expires_at)",
    "CREATE INDEX ix_assets_content ON assets(content_id)",
    "ALTER TABLE identity_audit_events DROP CONSTRAINT identity_audit_events_asset_id_check",
    f"ALTER TABLE identity_audit_events ADD FOREIGN KEY (asset_id) {ASSET}",
    "CREATE INDEX ix_identity_audit_asset ON identity_audit_events(asset_id)",
    f"""CREATE TABLE asset_upload_batches (
        batch_id uuid PRIMARY KEY, actor_id uuid NOT NULL {PRINCIPAL},
        operation text NOT NULL CHECK (operation IN ('upload','attach')),
        scope_key text NOT NULL CHECK (scope_key ~ '[^[:space:]]'),
        request_key text NOT NULL CHECK (request_key ~ '[^[:space:]]'),
        payload_digest bytea NOT NULL CHECK (octet_length(payload_digest)=32),
        received_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        state text NOT NULL CHECK (state IN ('open','sealed','expired')),
        UNIQUE(actor_id,operation,scope_key,request_key)
    )""",
    "CREATE INDEX ix_asset_batches_actor_time ON asset_upload_batches(actor_id,received_at)",
    f"""CREATE TABLE occurrences (
        occurrence_id uuid PRIMARY KEY,
        batch_id uuid NOT NULL REFERENCES asset_upload_batches(batch_id) {RESTRICT},
        ordinal bigint NOT NULL CHECK (ordinal >= 0),
        asset_id uuid {ASSET}, doc_id uuid CHECK (doc_id IS NULL),
        receipt_digest bytea NOT NULL CHECK (octet_length(receipt_digest)=32),
        state text NOT NULL CHECK (state IN ('pending','registered','rejected','redacted')),
        CHECK (state <> 'registered' OR asset_id IS NOT NULL),
        CHECK (state <> 'redacted' OR (asset_id IS NULL AND doc_id IS NULL)),
        UNIQUE(batch_id,ordinal)
    )""",
    "CREATE INDEX ix_occurrences_state ON occurrences(state)",
    "CREATE INDEX ix_occurrences_asset ON occurrences(asset_id)",
    "CREATE INDEX ix_occurrences_doc ON occurrences(doc_id)",
    f"""CREATE TABLE pins (
        pin_id uuid PRIMARY KEY, asset_id uuid {ASSET},
        doc_id uuid CHECK (doc_id IS NULL), run_id uuid CHECK (run_id IS NULL),
        version_id uuid CHECK (version_id IS NULL), artifact_id uuid CHECK (artifact_id IS NULL),
        index_id uuid CHECK (index_id IS NULL), reader_id uuid {PRINCIPAL},
        object_id uuid NOT NULL, generation bigint NOT NULL CHECK (generation > 0),
        purpose text NOT NULL CHECK (purpose IN ('source','input','output','publication','history','stream','restore')),
        expires_at timestamptz CHECK (isfinite(expires_at)), released_at timestamptz,
        CHECK (num_nonnulls({','.join(HOLDERS)})=1),
        CHECK (purpose NOT IN ('stream','history','restore') OR expires_at IS NOT NULL), {OBJECT}
    )""",
    *(f"CREATE INDEX ix_pins_{col} ON pins({col})" for col in HOLDERS),
    *(f"""CREATE UNIQUE INDEX uq_pins_{col} ON pins({col},object_id,generation,purpose)
          WHERE released_at IS NULL AND {col} IS NOT NULL""" for col in HOLDERS),
    "CREATE INDEX ix_pins_object_release ON pins(object_id,generation,released_at)",
    "CREATE INDEX ix_pins_expiry ON pins(expires_at)",
    f"""CREATE TABLE deletion_records (
        deletion_id uuid PRIMARY KEY, actor_id uuid NOT NULL {PRINCIPAL}, asset_id uuid {ASSET},
        doc_id uuid CHECK (doc_id IS NULL), kb_id uuid CHECK (kb_id IS NULL),
        permanent boolean NOT NULL, requested_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        state text NOT NULL CHECK (state IN ('revoked','retained','waiting','purging','verified','failed')),
        CHECK (num_nonnulls(asset_id,doc_id,kb_id)=1)
    )""",
    "CREATE INDEX ix_deletions_actor_time ON deletion_records(actor_id,requested_at)",
    *(f"CREATE INDEX ix_deletions_{col} ON deletion_records({col})" for col in ("asset_id","doc_id","kb_id")),
    f"""CREATE TABLE cleanups (
        cleanup_id uuid PRIMARY KEY, object_id uuid NOT NULL, generation bigint NOT NULL CHECK (generation > 0),
        phase text NOT NULL CHECK (phase IN ('grace','cancelled','deleting','retry','finalized')),
        marked_at timestamptz NOT NULL, not_before timestamptz NOT NULL CHECK (not_before >= marked_at),
        executor_id uuid {PRINCIPAL}, execution_id uuid UNIQUE, lease_until timestamptz,
        retry_count bigint NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
        retry_at timestamptz, error text CHECK (error ~ '[^[:space:]]'),
        proof jsonb CHECK (jsonb_typeof(proof)='object'), {REV}, {OBJECT},
        CHECK (num_nonnulls(executor_id,execution_id,lease_until)=CASE WHEN phase='deleting' THEN 3 ELSE 0 END),
        CHECK (num_nonnulls(retry_at,error)=CASE WHEN phase='retry' THEN 2 ELSE 0 END),
        CHECK ((phase='finalized')=(proof IS NOT NULL))
    )""",
    """CREATE UNIQUE INDEX uq_cleanups_current ON cleanups(object_id,generation)
       WHERE phase IN ('grace','deleting','retry')""",
    "CREATE INDEX ix_cleanups_object ON cleanups(object_id,generation)",
    "CREATE INDEX ix_cleanups_executor ON cleanups(executor_id)",
    "CREATE INDEX ix_cleanups_retry ON cleanups(phase,retry_at)",
    "CREATE INDEX ix_cleanups_deadline ON cleanups(phase,not_before)",
)

GRANTS = (
    "GRANT USAGE ON SEQUENCE storage_generation TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE (state,rev) ON stored_objects,contents TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE (state,rev,policy_epoch,ephemeral,expires_at) ON assets TO cdp_v5_app",
    "GRANT SELECT, INSERT ON asset_upload_batches,occurrences TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE (released_at) ON pins TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE (phase,rev) ON cleanups TO cdp_v5_app",
    "GRANT INSERT ON deletion_records TO cdp_v5_app",
)


def upgrade():
    for statement in DDL + GRANTS:
        op.execute(statement)


def downgrade():
    raise RuntimeError("Restore a verified backup and reconcile revocations and object generations first.")

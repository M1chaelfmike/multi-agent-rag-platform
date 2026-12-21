"""Independent knowledge resources, explicit grants and source protection."""
from alembic import op

revision = "20261213_0020"
down_revision = "20261213_0019"
branch_labels = depends_on = None

RESTRICT = "ON DELETE RESTRICT ON UPDATE RESTRICT"
PRINCIPAL = f"REFERENCES principals(principal_id) {RESTRICT}"
KB = f"REFERENCES v5_knowledge_bases(kb_id) {RESTRICT}"
DOC = f"REFERENCES kb_documents(kb_document_id) {RESTRICT}"
GRANT = f"REFERENCES resource_grants(grant_id) {RESTRICT}"
EMPTY = """target_run_id IS NULL AND display_version_id IS NULL
           AND retrieval_version_id IS NULL AND candidate_version_id IS NULL"""

DDL = (
    f"""CREATE TABLE v5_knowledge_bases (
        kb_id uuid PRIMARY KEY, owner_id uuid NOT NULL {PRINCIPAL},
        slug text NOT NULL CHECK (slug ~ '[^[:space:]]'),
        state text NOT NULL CHECK (state IN ('active','archived','deleting','gone')),
        policy_epoch bigint NOT NULL DEFAULT 0 CHECK (policy_epoch>=0),
        settings jsonb NOT NULL CHECK (jsonb_typeof(settings)='object'),
        config_rev bigint NOT NULL DEFAULT 0 CHECK (config_rev>=0),
        active_generation bigint CHECK (active_generation>0),
        binding_rev bigint NOT NULL DEFAULT 0 CHECK (binding_rev>=0),
        rev bigint NOT NULL DEFAULT 0 CHECK (rev>=0)
    )""",
    "CREATE UNIQUE INDEX uq_v5_kb_active ON v5_knowledge_bases(owner_id,slug) WHERE state='active'",
    "CREATE INDEX ix_v5_kb_state ON v5_knowledge_bases(state,owner_id)",
    "CREATE INDEX ix_v5_kb_owner ON v5_knowledge_bases(owner_id)",
    f"""CREATE TABLE kb_documents (
        kb_document_id uuid PRIMARY KEY, kb_id uuid NOT NULL {KB},
        content_id uuid NOT NULL REFERENCES contents(content_id) {RESTRICT},
        creator_id uuid NOT NULL {PRINCIPAL}, name text NOT NULL CHECK (name ~ '[^[:space:]]'),
        confidential boolean NOT NULL DEFAULT true,
        state text NOT NULL CHECK (state IN ('active','blocked','retired')),
        overrides jsonb CHECK (jsonb_typeof(overrides)='object'),
        metadata jsonb NOT NULL CHECK (jsonb_typeof(metadata)='object'),
        metadata_rev bigint NOT NULL DEFAULT 0 CHECK (metadata_rev>=0),
        policy_epoch bigint NOT NULL DEFAULT 0 CHECK (policy_epoch>=0),
        publish_generation bigint NOT NULL DEFAULT 0 CHECK (publish_generation>=0),
        target_run_id uuid, display_version_id uuid, retrieval_version_id uuid, candidate_version_id uuid,
        rev bigint NOT NULL DEFAULT 0 CHECK (rev>=0),
        UNIQUE(kb_id,kb_document_id), UNIQUE(kb_document_id,content_id),
        CHECK (target_run_id IS NULL OR publish_generation>0),
        CHECK (retrieval_version_id IS NULL OR
               (display_version_id IS NOT NULL AND retrieval_version_id=display_version_id)),
        CHECK (candidate_version_id<>display_version_id),
        CHECK (state='active' OR ({EMPTY})),
        CONSTRAINT doc_pending_composite_fks CHECK ({EMPTY})
    )""",
    "CREATE INDEX ix_doc_listing ON kb_documents(kb_id,state,name)",
    "CREATE INDEX ix_doc_content ON kb_documents(kb_id,content_id)",
    "CREATE INDEX ix_doc_original ON kb_documents(content_id)",
    "CREATE INDEX ix_doc_creator ON kb_documents(creator_id)",
    f"""CREATE TABLE resource_grants (
        grant_id uuid PRIMARY KEY, grantee_id uuid NOT NULL {PRINCIPAL},
        kb_id uuid {KB}, doc_id uuid {DOC}, asset_id uuid REFERENCES assets(asset_id) {RESTRICT},
        action text NOT NULL CHECK (action IN ('view','use','add','reuse','modify','process','control',
            'select','preview','history','download','search','grant','delete','manage')),
        effect text NOT NULL CHECK (effect IN ('allow','deny')), expiry timestamptz, revoked_at timestamptz,
        rev bigint NOT NULL DEFAULT 0 CHECK (rev>=0), CHECK (num_nonnulls(kb_id,doc_id,asset_id)=1)
    )""",
    "CREATE INDEX ix_grant_action ON resource_grants(action,expiry)",
    "CREATE INDEX ix_grantee ON resource_grants(grantee_id)",
    "ALTER TABLE identity_audit_events ADD CHECK (num_nonnulls(grant_id,doc_id,asset_id,kb_id)<=1)",
    "GRANT SELECT, INSERT, UPDATE(slug,state,policy_epoch,settings,config_rev,rev) ON v5_knowledge_bases TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE(name,state,policy_epoch,overrides,rev) ON kb_documents TO cdp_v5_app",
    "GRANT SELECT, INSERT, UPDATE(revoked_at,rev) ON resource_grants TO cdp_v5_app",
)


def upgrade():
    for statement in DDL:
        op.execute(statement)
    for col in ("kb_id", "doc_id", "asset_id"):
        op.execute(f"CREATE UNIQUE INDEX uq_grant_{col} ON resource_grants(grantee_id,{col},action) "
                   f"WHERE revoked_at IS NULL AND {col} IS NOT NULL")
        op.execute(f"CREATE INDEX ix_grant_{col} ON resource_grants({col})")
    for table, col, target in (
        ("identity_audit_events", "kb_id", KB), ("identity_audit_events", "doc_id", DOC),
        ("identity_audit_events", "grant_id", GRANT), ("occurrences", "doc_id", DOC),
        ("pins", "doc_id", DOC), ("deletion_records", "doc_id", DOC), ("deletion_records", "kb_id", KB),
    ):
        op.execute(f"ALTER TABLE {table} DROP CONSTRAINT {table}_{col}_check, ADD FOREIGN KEY ({col}) {target}")
        if table == "identity_audit_events":
            op.execute(f"CREATE INDEX ix_identity_audit_{col} ON {table}({col})")


def downgrade():
    raise RuntimeError("Knowledge identities require a verified recovery plan")

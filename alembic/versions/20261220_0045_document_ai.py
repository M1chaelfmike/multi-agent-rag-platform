"""Independent metadata jobs and version-bound results. No startup backfill."""
from alembic import op

revision = "20261220_0045"
down_revision = "20261220_0044"
branch_labels = depends_on = None


def upgrade():
    stages = "'MARKDOWN','VLM_CAPTION','CHUNK','EMBEDDING','MILVUS','PUBLISHED','DOCUMENT_AI'"
    for table, column, choices in (
        ("update_jobs", "start_stage", stages),
        ("update_jobs", "target_stage", stages),
        ("run_stages", "stage", stages),
        ("run_attempts", "stage", stages),
        ("processing_events", "stage", "'UPLOAD'," + stages),
        ("update_jobs", "run_kind", "'bulk_update','start','continue','reprocess','document_ai'"),
        ("processing_entries", "kind", "'upload','replace','retry','bulk_update','config_change',"
                                       "'start','continue','reprocess','document_ai'"),
    ):
        name = f"v5_document_{table}"
        op.execute(f"""ALTER TABLE {name} DROP CONSTRAINT {name}_{column}_check,
                       ADD CONSTRAINT {name}_{column}_check CHECK ({column} IN ({choices}))""")
    for statement in DDL.strip().split(";"):
        op.execute(statement)
    for name, kind in (("v5_document_update_jobs", "run_kind"), ("v5_document_processing_entries", "kind")):
        op.execute(f"ALTER TABLE {name} ENABLE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY api_access ON {name} TO cdp_v5_app USING (true)")
        op.execute(f"CREATE POLICY worker_read ON {name} FOR SELECT TO cdp_v5_worker USING (true)")
        op.execute(f"CREATE POLICY worker_update ON {name} FOR UPDATE TO cdp_v5_worker USING (true)")
        op.execute(f"CREATE POLICY worker_auto ON {name} FOR INSERT TO cdp_v5_worker "
                   f"WITH CHECK ({kind}='document_ai' AND state='queued')")
        op.execute(f"GRANT INSERT ON {name} TO cdp_v5_worker")


DDL = """
ALTER TABLE v5_document_update_jobs ADD CONSTRAINT ck_document_ai_stage CHECK (
    (run_kind='document_ai')=(target_stage='DOCUMENT_AI') AND
    (run_kind='document_ai')=(start_stage='DOCUMENT_AI')
);
DROP INDEX uq_s78_one_active_update;
CREATE UNIQUE INDEX uq_s78_one_active_update ON v5_document_update_jobs(document_id,(run_kind='document_ai'))
 WHERE state IN ('queued','running');
CREATE TABLE v5_document_ai_edits (
 document_id uuid PRIMARY KEY REFERENCES v5_documents ON DELETE CASCADE,
 markdown_id uuid,
 fields jsonb NOT NULL CHECK (jsonb_typeof(fields)='object'),
 revision bigint NOT NULL CHECK (revision>0),
 edited_by uuid NOT NULL REFERENCES principals(principal_id),
 edited_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE v5_document_ai_runs (
 job_id uuid PRIMARY KEY REFERENCES v5_document_update_jobs ON DELETE CASCADE,
 document_id uuid NOT NULL,
 source_version_id uuid NOT NULL,
 markdown_id uuid NOT NULL,
 kb_id uuid,
 actor_epoch bigint NOT NULL,
 mode text NOT NULL CHECK (mode IN ('missing','regenerate')),
 binding jsonb NOT NULL CHECK (jsonb_typeof(binding)='object'),
 sent smallint NOT NULL DEFAULT 0 CHECK (sent BETWEEN 0 AND 2),
 result jsonb,
 generated_at timestamptz,
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK ((generated_at IS NULL)=(result IS NULL)),
 CHECK (result IS NULL OR (sent>0 AND jsonb_typeof(result)='object')),
 FOREIGN KEY (document_id,source_version_id) REFERENCES v5_document_source_versions(document_id,source_version_id) ON DELETE CASCADE,
 FOREIGN KEY (source_version_id,markdown_id) REFERENCES v5_document_markdown_versions(source_version_id,markdown_id) ON DELETE CASCADE
);
CREATE INDEX ix_document_ai_version ON v5_document_ai_runs(document_id,markdown_id,created_at DESC);
GRANT SELECT,INSERT,UPDATE(fields,revision,edited_by,edited_at,markdown_id) ON v5_document_ai_edits TO cdp_v5_app;
GRANT SELECT ON v5_document_ai_edits TO cdp_v5_worker;
GRANT SELECT,INSERT ON v5_document_ai_runs TO cdp_v5_app;
GRANT SELECT,INSERT,UPDATE(sent,result,generated_at) ON v5_document_ai_runs TO cdp_v5_worker
"""


def downgrade():
    raise RuntimeError("Preserve manual overrides and job history via verified restore")

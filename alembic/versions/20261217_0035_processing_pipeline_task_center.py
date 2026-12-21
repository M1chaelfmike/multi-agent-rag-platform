"""Phase 4 full document processing pipeline & Task Center foundation.

Forward-only, non-destructive migration that:
- Extends v5_document_processing_entries.kind for explicit start/continue/reprocess runs.
- Extends v5_document_update_jobs with run metadata (run_number, run_kind, parent_job_id,
  start_stage, target_stage, force_rebuild, cancellation_requested_at, stage_summary)
  and allows 'cancelled' state without altering v5_document_source_versions.target_stage.
- Adds v5_document_run_stages and v5_document_run_attempts (UUID PKs, no sequences,
  ON DELETE CASCADE from v5_document_update_jobs) for 6-stage tracking and retry attempts.
- Adds append-only v5_document_processing_events (UUID PK, no sequences, ON DELETE CASCADE
  from v5_documents) for immutable lifecycle and execution history.
- Grants least-privilege column/table permissions to cdp_v5_app.
"""
from alembic import op


revision = "20261217_0035"
down_revision = "20261216_0034"
branch_labels = None
depends_on = None

DDL = (
    # 1. Expand v5_document_processing_entries.kind
    """ALTER TABLE v5_document_processing_entries
       DROP CONSTRAINT IF EXISTS v5_document_processing_entries_kind_check""",
    """ALTER TABLE v5_document_processing_entries
       ADD CONSTRAINT v5_document_processing_entries_kind_check CHECK (
         kind IN ('upload','replace','retry','bulk_update','config_change','start','continue','reprocess')
       )""",

    # 2. Extend v5_document_update_jobs with run-level stage & lineage fields
    """ALTER TABLE v5_document_update_jobs
       ADD COLUMN run_number integer NOT NULL DEFAULT 1,
       ADD COLUMN run_kind text NOT NULL DEFAULT 'bulk_update',
       ADD COLUMN parent_job_id uuid NULL REFERENCES v5_document_update_jobs(job_id) ON DELETE SET NULL,
       ADD COLUMN start_stage text NOT NULL DEFAULT 'MARKDOWN',
       ADD COLUMN target_stage text NOT NULL DEFAULT 'PUBLISHED',
       ADD COLUMN force_rebuild boolean NOT NULL DEFAULT false,
       ADD COLUMN cancellation_requested_at timestamptz NULL,
       ADD COLUMN cancellation_requested_by uuid NULL REFERENCES principals(principal_id) ON DELETE SET NULL,
       ADD COLUMN stage_summary jsonb NOT NULL DEFAULT '{}'::jsonb""",
    """ALTER TABLE v5_document_update_jobs
       DROP CONSTRAINT IF EXISTS v5_document_update_jobs_state_check""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_state_check CHECK (
         state IN ('queued','running','succeeded','failed','cancelled')
       )""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_run_number_check CHECK (run_number > 0)""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_run_kind_check CHECK (
         run_kind IN ('bulk_update','start','continue','reprocess')
       )""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_start_stage_check CHECK (
         start_stage IN ('MARKDOWN','CHUNK','EMBEDDING','MILVUS','PUBLISHED')
       )""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_target_stage_check CHECK (
         target_stage IN ('MARKDOWN','CHUNK','EMBEDDING','MILVUS','PUBLISHED')
       )""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_stage_summary_check CHECK (
         jsonb_typeof(stage_summary) = 'object'
       )""",
    """ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_parent_self_check CHECK (
         parent_job_id IS NULL OR parent_job_id <> job_id
       )""",
    """CREATE INDEX ix_s79_update_jobs_chain_run
       ON v5_document_update_jobs(document_id, source_version_id, run_number DESC, created_at DESC)""",

    # 3. Per-run, per-stage execution records (5 executable stages; UPLOAD is pre-completed on source_version)
    """CREATE TABLE v5_document_run_stages (
         stage_row_id uuid PRIMARY KEY,
         job_id uuid NOT NULL REFERENCES v5_document_update_jobs(job_id) ON DELETE CASCADE,
         document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE CASCADE,
         source_version_id uuid NOT NULL REFERENCES v5_document_source_versions(source_version_id) ON DELETE CASCADE,
         stage text NOT NULL CHECK (stage IN ('MARKDOWN','CHUNK','EMBEDDING','MILVUS','PUBLISHED')),
         state text NOT NULL CHECK (
           state IN ('pending','queued','running','succeeded','reused','failed','cancelled','skipped','uninvolved')
         ),
         attempt_count integer NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
         reused boolean NOT NULL DEFAULT false,
         reused_from_job_id uuid NULL REFERENCES v5_document_update_jobs(job_id) ON DELETE SET NULL,
         reused_from_run_number integer NULL CHECK (reused_from_run_number IS NULL OR reused_from_run_number > 0),
         artifact_ids jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(artifact_ids) = 'array'),
         config_fingerprint text NULL,
         error_code text NULL,
         error_message text NULL,
         started_at timestamptz NULL,
         finished_at timestamptz NULL,
         duration_ms bigint NULL CHECK (duration_ms IS NULL OR duration_ms >= 0),
         detail jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(detail) = 'object'),
         updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
         UNIQUE (job_id, stage)
       )""",
    """CREATE INDEX ix_s79_run_stages_job ON v5_document_run_stages(job_id)""",
    """CREATE INDEX ix_s79_run_stages_chain_stage
       ON v5_document_run_stages(document_id, source_version_id, stage, state)""",

    # 4. Append-only per-stage attempt ledger (retry adds a new attempt, never overwrites prior failures)
    """CREATE TABLE v5_document_run_attempts (
         attempt_row_id uuid PRIMARY KEY,
         job_id uuid NOT NULL REFERENCES v5_document_update_jobs(job_id) ON DELETE CASCADE,
         stage_row_id uuid NOT NULL REFERENCES v5_document_run_stages(stage_row_id) ON DELETE CASCADE,
         document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE CASCADE,
         source_version_id uuid NOT NULL REFERENCES v5_document_source_versions(source_version_id) ON DELETE CASCADE,
         stage text NOT NULL CHECK (stage IN ('MARKDOWN','CHUNK','EMBEDDING','MILVUS','PUBLISHED')),
         attempt_number integer NOT NULL CHECK (attempt_number > 0),
         state text NOT NULL CHECK (state IN ('running','succeeded','reused','failed','cancelled','lost')),
         worker_id uuid NULL,
         lease_token uuid NULL,
         reused boolean NOT NULL DEFAULT false,
         reused_from_job_id uuid NULL REFERENCES v5_document_update_jobs(job_id) ON DELETE SET NULL,
         artifact_ids jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(artifact_ids) = 'array'),
         error_code text NULL,
         error_message text NULL,
         started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
         finished_at timestamptz NULL,
         duration_ms bigint NULL CHECK (duration_ms IS NULL OR duration_ms >= 0),
         detail jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(detail) = 'object'),
         UNIQUE (stage_row_id, attempt_number)
       )""",
    """CREATE INDEX ix_s79_run_attempts_job ON v5_document_run_attempts(job_id, started_at DESC)""",

    # 5. Append-only immutable processing history events
    """CREATE TABLE v5_document_processing_events (
         event_id uuid PRIMARY KEY,
         document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE CASCADE,
         source_version_id uuid NULL REFERENCES v5_document_source_versions(source_version_id) ON DELETE CASCADE,
         job_id uuid NULL REFERENCES v5_document_update_jobs(job_id) ON DELETE CASCADE,
         run_number integer NULL CHECK (run_number IS NULL OR run_number > 0),
         stage text NULL CHECK (
           stage IS NULL OR stage IN ('UPLOAD','MARKDOWN','CHUNK','EMBEDDING','MILVUS','PUBLISHED')
         ),
         attempt_number integer NULL CHECK (attempt_number IS NULL OR attempt_number > 0),
         event_type text NOT NULL CHECK (char_length(btrim(event_type)) >= 1 AND char_length(event_type) <= 80),
         state text NOT NULL CHECK (char_length(btrim(state)) >= 1 AND char_length(state) <= 40),
         actor_id uuid NULL REFERENCES principals(principal_id) ON DELETE SET NULL,
         executor_type text NOT NULL DEFAULT 'system' CHECK (executor_type IN ('user','worker','system')),
         duration_ms bigint NULL CHECK (duration_ms IS NULL OR duration_ms >= 0),
         error_code text NULL,
         error_message text NULL,
         detail jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(detail) = 'object'),
         created_at timestamptz NOT NULL DEFAULT clock_timestamp()
       )""",
    """CREATE INDEX ix_s79_processing_events_doc
       ON v5_document_processing_events(document_id, created_at DESC, event_id)""",
    """CREATE INDEX ix_s79_processing_events_job
       ON v5_document_processing_events(job_id, created_at DESC, event_id)""",

    # 6. Least-privilege grants to cdp_v5_app
    """GRANT UPDATE(
         run_number, run_kind, parent_job_id, start_stage, target_stage,
         force_rebuild, cancellation_requested_at, cancellation_requested_by, stage_summary
       ) ON v5_document_update_jobs TO cdp_v5_app""",
    """GRANT SELECT, INSERT, UPDATE(
         state, attempt_count, reused, reused_from_job_id, reused_from_run_number,
         artifact_ids, config_fingerprint, error_code, error_message,
         started_at, finished_at, duration_ms, detail, updated_at
       ) ON v5_document_run_stages TO cdp_v5_app""",
    """GRANT SELECT, INSERT, UPDATE(
         state, worker_id, lease_token, reused, reused_from_job_id, artifact_ids,
         error_code, error_message, finished_at, duration_ms, detail
       ) ON v5_document_run_attempts TO cdp_v5_app""",
    """GRANT SELECT, INSERT ON v5_document_processing_events TO cdp_v5_app""",
)


def upgrade():
    for statement in DDL:
        op.execute(statement)


def downgrade():
    raise RuntimeError("Phase 4 processing pipeline migration is forward-only")

"""Add VLM_CAPTION stage to V5 document processing stage CHECK constraints.

Forward-only, non-destructive migration that allows 'VLM_CAPTION' in:
- v5_document_source_versions.target_stage
- v5_document_update_jobs.start_stage / target_stage
- v5_document_run_stages.stage
- v5_document_run_attempts.stage
- v5_document_processing_events.stage
"""
from alembic import op


revision = "20261217_0036"
down_revision = "20261217_0035"
branch_labels = None
depends_on = None

ALL_STAGES = "('UPLOAD','MARKDOWN','VLM_CAPTION','CHUNK','EMBEDDING','MILVUS','PUBLISHED')"
EXEC_STAGES = "('MARKDOWN','VLM_CAPTION','CHUNK','EMBEDDING','MILVUS','PUBLISHED')"

DDL = (
    """ALTER TABLE v5_document_source_versions
       DROP CONSTRAINT IF EXISTS v5_document_source_target_stage_check""",
    f"""ALTER TABLE v5_document_source_versions
       ADD CONSTRAINT v5_document_source_target_stage_check CHECK (target_stage IN {ALL_STAGES})""",

    """ALTER TABLE v5_document_update_jobs
       DROP CONSTRAINT IF EXISTS v5_document_update_jobs_start_stage_check""",
    f"""ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_start_stage_check CHECK (start_stage IN {EXEC_STAGES})""",

    """ALTER TABLE v5_document_update_jobs
       DROP CONSTRAINT IF EXISTS v5_document_update_jobs_target_stage_check""",
    f"""ALTER TABLE v5_document_update_jobs
       ADD CONSTRAINT v5_document_update_jobs_target_stage_check CHECK (target_stage IN {EXEC_STAGES})""",

    """ALTER TABLE v5_document_run_stages
       DROP CONSTRAINT IF EXISTS v5_document_run_stages_stage_check""",
    f"""ALTER TABLE v5_document_run_stages
       ADD CONSTRAINT v5_document_run_stages_stage_check CHECK (stage IN {EXEC_STAGES})""",

    """ALTER TABLE v5_document_run_attempts
       DROP CONSTRAINT IF EXISTS v5_document_run_attempts_stage_check""",
    f"""ALTER TABLE v5_document_run_attempts
       ADD CONSTRAINT v5_document_run_attempts_stage_check CHECK (stage IN {EXEC_STAGES})""",

    """ALTER TABLE v5_document_processing_events
       DROP CONSTRAINT IF EXISTS v5_document_processing_events_stage_check""",
    f"""ALTER TABLE v5_document_processing_events
       ADD CONSTRAINT v5_document_processing_events_stage_check CHECK (stage IS NULL OR stage IN {ALL_STAGES})""",
)


def upgrade() -> None:
    for statement in DDL:
        op.execute(statement)


def downgrade() -> None:
    raise RuntimeError("Forward-only migration 20261217_0036 cannot be downgraded")

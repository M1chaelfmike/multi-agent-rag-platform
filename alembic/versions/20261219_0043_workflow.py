"""Shared experiments and execution journal. No document-worker access."""
from alembic import op

revision = "20261219_0043"
down_revision = "20261219_0042"
branch_labels = depends_on = None


def upgrade():
    for statement in DDL.split(";"):
        if statement.strip():
            op.execute(statement)


DDL = """
CREATE TABLE v5_workflow_schemes (
    scheme_id uuid PRIMARY KEY,
    name varchar(120) NOT NULL CHECK (length(trim(name)) > 0),
    description text NOT NULL,
    config jsonb NOT NULL,
    row_version bigint NOT NULL DEFAULT 1 CHECK (row_version > 0),
    created_by uuid NOT NULL REFERENCES principals(principal_id),
    updated_by uuid NOT NULL REFERENCES principals(principal_id),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    deleted_at timestamptz
);
CREATE TABLE v5_workflow_runs (
    run_id uuid PRIMARY KEY,
    actor_id uuid NOT NULL REFERENCES principals(principal_id),
    scheme_id uuid REFERENCES v5_workflow_schemes(scheme_id),
    idempotency_key uuid NOT NULL,
    request_digest char(64) NOT NULL,
    frozen_digest bytea NOT NULL,
    snapshot jsonb,
    question text,
    usage_summary jsonb,
    status text NOT NULL CHECK (status IN ('queued','running','cancelling','completed','failed','cancelled')),
    source text CHECK (source IN ('RAG','LLM','LLM_FALLBACK','SYSTEM','INSUFFICIENT_EVIDENCE')),
    result jsonb,
    error_code varchar(80),
    last_seq bigint NOT NULL DEFAULT 0,
    pruned_through bigint NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    started_at timestamptz,
    finished_at timestamptz,
    cancel_requested_at timestamptz,
    lease_until timestamptz,
    UNIQUE(actor_id, idempotency_key),
    CHECK ((snapshot IS NULL AND question IS NULL AND finished_at IS NOT NULL)
        OR (snapshot IS NOT NULL AND question IS NOT NULL AND
            frozen_digest=sha256(convert_to(jsonb_build_array(question,snapshot)::text,'UTF8')))),
    CHECK ((finished_at IS NOT NULL) = (status IN ('completed','failed','cancelled')))
);
CREATE INDEX ix_workflow_history ON v5_workflow_runs(actor_id,created_at DESC);
CREATE INDEX ix_workflow_expiry ON v5_workflow_runs(finished_at);
CREATE TABLE v5_workflow_node_executions (
    execution_id uuid PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES v5_workflow_runs ON DELETE CASCADE,
    node_key varchar(48) NOT NULL,
    round_no smallint NOT NULL CHECK (round_no BETWEEN 1 AND 4),
    status text NOT NULL CHECK (status IN ('running','completed','failed','skipped','disabled','cancelled','degraded')),
    input_data jsonb,
    output_data jsonb,
    reason varchar(80),
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    UNIQUE(run_id,node_key,round_no),
    UNIQUE(run_id,execution_id)
);
CREATE UNIQUE INDEX ix_workflow_active_node ON v5_workflow_node_executions(run_id) WHERE status='running';
CREATE TABLE v5_workflow_events (
    run_id uuid NOT NULL REFERENCES v5_workflow_runs ON DELETE CASCADE,
    seq bigint NOT NULL CHECK(seq>0),
    execution_id uuid,
    kind varchar(48) NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (run_id,seq),
    FOREIGN KEY (run_id,execution_id) REFERENCES v5_workflow_node_executions(run_id,execution_id) ON DELETE CASCADE
);
CREATE TABLE v5_workflow_evidence (
    run_id uuid NOT NULL REFERENCES v5_workflow_runs ON DELETE CASCADE,
    evidence_id uuid NOT NULL,
    ref integer CHECK(ref>0),
    document_id uuid NOT NULL,
    source_version_id uuid NOT NULL,
    markdown_id uuid NOT NULL,
    build_id uuid NOT NULL,
    chunk_id uuid NOT NULL,
    seq integer NOT NULL CHECK(seq>=0),
    index_version_id uuid NOT NULL,
    kb_ids uuid[] NOT NULL CHECK(cardinality(kb_ids)>0),
    provenance jsonb NOT NULL,
    PRIMARY KEY(run_id,evidence_id),
    UNIQUE(run_id,ref)
);
ALTER TABLE model_calls
    ADD COLUMN ttft_ms bigint CHECK(ttft_ms >= 0),
    ADD COLUMN cached_input_tokens bigint CHECK(cached_input_tokens >= 0),
    ADD COLUMN reasoning_tokens bigint CHECK(reasoning_tokens >= 0);
CREATE INDEX ix_model_calls_node ON model_calls(agent_node_id) WHERE agent_node_id IS NOT NULL;
GRANT SELECT,INSERT ON v5_workflow_schemes,v5_workflow_runs,v5_workflow_node_executions,
    v5_workflow_events,v5_workflow_evidence TO cdp_v5_app;
GRANT UPDATE(name,description,config,row_version,updated_by,updated_at,deleted_at)
    ON v5_workflow_schemes TO cdp_v5_app;
GRANT UPDATE(status,source,result,error_code,last_seq,pruned_through,started_at,finished_at,
    cancel_requested_at,lease_until,snapshot,question,usage_summary) ON v5_workflow_runs TO cdp_v5_app;
GRANT UPDATE(status,output_data,reason,finished_at) ON v5_workflow_node_executions TO cdp_v5_app;
GRANT DELETE ON v5_workflow_runs,v5_workflow_node_executions,v5_workflow_events,v5_workflow_evidence TO cdp_v5_app
"""


def downgrade():
    raise RuntimeError("Workflow history requires a verified restore")

"""S5. New queue only. Existing V4 leases and artifacts never enter this domain."""
from alembic import op

revision = "20261214_0022"
down_revision = "20261213_0021"

DDL = """
CREATE TABLE v5_runs (
 run_id uuid PRIMARY KEY, doc_id uuid NOT NULL, actor_id uuid NOT NULL REFERENCES principals,
 occurrence_id uuid REFERENCES occurrences, parent_id uuid, content_id uuid NOT NULL,
 request_key text NOT NULL CHECK(length(request_key) BETWEEN 1 AND 128),
 request_digest bytea NOT NULL CHECK(octet_length(request_digest)=32),
 target integer NOT NULL CHECK(target=1), mode text NOT NULL CHECK(mode IN ('initial','advance','retry')),
 snapshot jsonb NOT NULL CHECK(jsonb_typeof(snapshot)='object'),
 completed_mask bigint NOT NULL DEFAULT 0 CHECK(completed_mask BETWEEN 0 AND 1),
 publish_generation bigint NOT NULL CHECK(publish_generation>0),
 publish_eligible boolean NOT NULL DEFAULT true,
 run_state text NOT NULL CHECK(run_state IN ('planned','queued','running','succeeded','failed','cancelled','superseded')),
 cancellation_state text NOT NULL DEFAULT 'none' CHECK(cancellation_state IN ('none','requested','cancelled')),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(), rev bigint NOT NULL DEFAULT 0 CHECK(rev>=0),
 service_id uuid NOT NULL REFERENCES principals, service_epoch bigint NOT NULL CHECK(service_epoch>=0),
 actor_epoch bigint NOT NULL CHECK(actor_epoch>=0), delegated_action text NOT NULL CHECK(delegated_action='process'),
 CHECK(actor_id<>service_id AND parent_id<>run_id),
 CHECK((run_state='cancelled')=(cancellation_state='cancelled')),
 CHECK(NOT publish_eligible OR (cancellation_state='none' AND run_state IN ('planned','queued','running'))),
 UNIQUE(doc_id,actor_id,request_key), UNIQUE(doc_id,run_id), UNIQUE(doc_id,publish_generation),
 UNIQUE(doc_id,publish_generation,run_id),
 FOREIGN KEY(doc_id,content_id) REFERENCES kb_documents(kb_document_id,content_id),
 FOREIGN KEY(doc_id,parent_id) REFERENCES v5_runs(doc_id,run_id)
);
CREATE INDEX ix_s5_doc_time ON v5_runs(doc_id,created_at,run_id);
CREATE INDEX ix_s5_state ON v5_runs(run_state);
CREATE TABLE v5_stages (
 stage_id uuid PRIMARY KEY, doc_id uuid NOT NULL, run_id uuid NOT NULL,
 step text NOT NULL CHECK(step='parse'), partition text NOT NULL CHECK(partition='root'),
 fp bytea CHECK(octet_length(fp)=32), due timestamptz NOT NULL, priority integer NOT NULL,
 attempt_count bigint NOT NULL DEFAULT 0, fencing_token bigint NOT NULL DEFAULT 0,
 current_attempt_id uuid, winner_id uuid, state text NOT NULL,
 rev bigint NOT NULL DEFAULT 0 CHECK(rev>=0),
 CHECK(state IN ('waiting','queued','running','retry_wait','blocked','failed','succeeded','cancelled')),
 CHECK((state='running')=(current_attempt_id IS NOT NULL)),
 CHECK((state='succeeded')=(winner_id IS NOT NULL)),
 CHECK(attempt_count=fencing_token AND fencing_token>=0 AND (state<>'running' OR fencing_token>0)),
 UNIQUE(run_id,step,partition), UNIQUE(doc_id,stage_id), UNIQUE(run_id,stage_id),
 FOREIGN KEY(doc_id,run_id) REFERENCES v5_runs(doc_id,run_id)
);
CREATE INDEX ix_s5_queue ON v5_stages(state,due,priority);
CREATE TABLE v5_dependencies (
 run_id uuid NOT NULL, stage_id uuid NOT NULL, prerequisite_id uuid NOT NULL,
 PRIMARY KEY(stage_id,prerequisite_id), CHECK(stage_id<>prerequisite_id),
 FOREIGN KEY(run_id,stage_id) REFERENCES v5_stages(run_id,stage_id),
 FOREIGN KEY(run_id,prerequisite_id) REFERENCES v5_stages(run_id,stage_id)
);
CREATE TABLE v5_attempts (
 attempt_id uuid PRIMARY KEY, run_id uuid NOT NULL, stage_id uuid NOT NULL,
 worker_id uuid NOT NULL REFERENCES principals, instance_id uuid NOT NULL,
 fencing_token bigint NOT NULL CHECK(fencing_token>0),
 lease_expires_at timestamptz NOT NULL, heartbeat timestamptz NOT NULL,
 progress bigint NOT NULL DEFAULT 0 CHECK(progress BETWEEN 0 AND 100),
 state text NOT NULL CHECK(state IN ('running','lost','failed','cancelled','succeeded')),
 error_code text, publication_digest bytea CHECK(octet_length(publication_digest)=32),
 namespace text NOT NULL UNIQUE, CHECK(lease_expires_at>heartbeat AND isfinite(lease_expires_at)),
 CHECK((state='succeeded')=(publication_digest IS NOT NULL)),
 UNIQUE(stage_id,fencing_token), UNIQUE(run_id,stage_id,attempt_id),
 UNIQUE(run_id,stage_id,attempt_id,fencing_token),
 FOREIGN KEY(run_id,stage_id) REFERENCES v5_stages(run_id,stage_id)
);
CREATE UNIQUE INDEX uq_s5_running ON v5_attempts(stage_id) WHERE state='running';
CREATE INDEX ix_s5_expiry ON v5_attempts(state,lease_expires_at);
ALTER TABLE v5_stages ADD FOREIGN KEY(run_id,stage_id,current_attempt_id,fencing_token)
 REFERENCES v5_attempts(run_id,stage_id,attempt_id,fencing_token),
 ADD FOREIGN KEY(run_id,stage_id,winner_id) REFERENCES v5_attempts(run_id,stage_id,attempt_id);
CREATE TABLE v5_artifacts (
 artifact_id uuid PRIMARY KEY, doc_id uuid NOT NULL, producer_id uuid NOT NULL,
 kind text NOT NULL CHECK(kind='parse'), slot text NOT NULL CHECK(slot='root'),
 reuse_scope_type text NOT NULL CHECK(reuse_scope_type='document'),
 reuse_scope_key uuid NOT NULL REFERENCES kb_documents CHECK(reuse_scope_key=doc_id),
 input_fp bytea NOT NULL CHECK(octet_length(input_fp)=32),
 config_fp bytea NOT NULL CHECK(octet_length(config_fp)=32),
 model_fp bytea NOT NULL CHECK(octet_length(model_fp)=32),
 implementation_rev text NOT NULL, schema_rev text NOT NULL, snapshot jsonb NOT NULL,
 sha bytea NOT NULL CHECK(octet_length(sha)=32), size bigint NOT NULL CHECK(size>0),
 object_id uuid NOT NULL UNIQUE, generation bigint NOT NULL CHECK(generation>0),
 state text NOT NULL CHECK(state IN ('verified','retired','purged')), verified_at timestamptz NOT NULL,
 UNIQUE(producer_id,kind,slot), UNIQUE(doc_id,artifact_id),
 FOREIGN KEY(doc_id,producer_id) REFERENCES v5_stages(doc_id,stage_id),
 FOREIGN KEY(object_id,generation) REFERENCES stored_objects(object_id,generation)
);
CREATE INDEX ix_s5_reuse ON v5_artifacts(reuse_scope_type,reuse_scope_key,kind,input_fp,config_fp,model_fp,implementation_rev,schema_rev,state);
CREATE INDEX ix_s5_verified ON v5_artifacts(doc_id,verified_at);
CREATE TABLE v5_artifact_inputs (
 doc_id uuid NOT NULL, child_id uuid NOT NULL, ordinal bigint NOT NULL CHECK(ordinal>=0),
 parent_id uuid NOT NULL, role text NOT NULL, PRIMARY KEY(child_id,ordinal), CHECK(child_id<>parent_id),
 FOREIGN KEY(doc_id,child_id) REFERENCES v5_artifacts(doc_id,artifact_id),
 FOREIGN KEY(doc_id,parent_id) REFERENCES v5_artifacts(doc_id,artifact_id)
);
CREATE INDEX ix_s5_parent ON v5_artifact_inputs(parent_id);
CREATE TABLE v5_stage_artifacts (
 doc_id uuid NOT NULL, stage_id uuid NOT NULL, direction text NOT NULL CHECK(direction IN ('input','output','reuse')),
 slot text NOT NULL, artifact_id uuid NOT NULL, PRIMARY KEY(stage_id,direction,slot),
 FOREIGN KEY(doc_id,stage_id) REFERENCES v5_stages(doc_id,stage_id),
 FOREIGN KEY(doc_id,artifact_id) REFERENCES v5_artifacts(doc_id,artifact_id)
);
CREATE INDEX ix_s5_consumer ON v5_stage_artifacts(artifact_id);
CREATE TABLE v5_versions (
 version_id uuid PRIMARY KEY, doc_id uuid NOT NULL, run_id uuid NOT NULL,
 publish_generation bigint NOT NULL CHECK(publish_generation>0), milestone integer NOT NULL CHECK(milestone=1),
 parse_id uuid NOT NULL, markdown_id uuid CHECK(markdown_id IS NULL), build_id uuid CHECK(build_id IS NULL),
 embedding_id uuid CHECK(embedding_id IS NULL), index_id uuid CHECK(index_id IS NULL),
 state text NOT NULL CHECK(state IN ('candidate','published','history','retired')),
 UNIQUE(doc_id,version_id), UNIQUE(run_id,milestone),
 FOREIGN KEY(doc_id,publish_generation,run_id) REFERENCES v5_runs(doc_id,publish_generation,run_id),
 FOREIGN KEY(doc_id,parse_id) REFERENCES v5_artifacts(doc_id,artifact_id)
);
CREATE INDEX ix_s5_version ON v5_versions(doc_id,state,publish_generation);
ALTER TABLE kb_documents DROP CONSTRAINT doc_pending_composite_fks,
 ADD FOREIGN KEY(kb_document_id,publish_generation,target_run_id) REFERENCES v5_runs(doc_id,publish_generation,run_id),
 ADD FOREIGN KEY(kb_document_id,display_version_id) REFERENCES v5_versions(doc_id,version_id),
 ADD FOREIGN KEY(kb_document_id,retrieval_version_id) REFERENCES v5_versions(doc_id,version_id),
 ADD FOREIGN KEY(kb_document_id,candidate_version_id) REFERENCES v5_versions(doc_id,version_id);
ALTER TABLE stored_objects DROP CONSTRAINT stored_objects_attempt_id_check,
 ADD FOREIGN KEY(attempt_id) REFERENCES v5_attempts;
GRANT UPDATE(publish_generation,target_run_id,display_version_id) ON kb_documents TO cdp_v5_app;
GRANT SELECT,INSERT,UPDATE(run_state,cancellation_state,publish_eligible,completed_mask,rev) ON v5_runs TO cdp_v5_app;
GRANT SELECT,INSERT,UPDATE(state,due,attempt_count,fencing_token,current_attempt_id,winner_id,rev) ON v5_stages TO cdp_v5_app;
GRANT SELECT,INSERT,UPDATE(state,heartbeat,lease_expires_at,progress,error_code,publication_digest) ON v5_attempts TO cdp_v5_app;
GRANT SELECT,INSERT,UPDATE(state) ON v5_versions TO cdp_v5_app;
GRANT SELECT,INSERT ON v5_artifacts,v5_stage_artifacts TO cdp_v5_app;
GRANT SELECT ON v5_dependencies,v5_artifact_inputs TO cdp_v5_app
"""


def upgrade():
    for statement in DDL.split(";"):
        op.execute(statement.strip())
    for column, table in (("run_id", "runs"), ("version_id", "versions"), ("artifact_id", "artifacts")):
        op.execute(f"ALTER TABLE pins DROP CONSTRAINT pins_{column}_check, "
                   f"ADD FOREIGN KEY({column}) REFERENCES v5_{table}")


def downgrade():
    raise RuntimeError("Restore a reconciled backup. Never revive prior leases.")

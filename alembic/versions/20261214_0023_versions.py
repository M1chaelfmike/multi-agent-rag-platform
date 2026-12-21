"""S6. Extend the 0022 target and AV domains. No invented legacy provenance."""
from alembic import op

revision = "20261214_0023"
down_revision = "20261214_0022"

DDL = """
ALTER TABLE v5_runs DROP CONSTRAINT v5_runs_target_check, DROP CONSTRAINT v5_runs_mode_check,
 DROP CONSTRAINT v5_runs_completed_mask_check,
 ADD CHECK(target IN (1,2)), ADD CHECK(mode IN ('initial','advance','retry') OR (target=2 AND mode='vlm')),
 ADD CHECK(completed_mask IN (0,1) OR (target=2 AND completed_mask=3));
ALTER TABLE v5_stages DROP CONSTRAINT v5_stages_step_check, ADD CHECK(step IN ('parse','vlm_markdown'));
ALTER TABLE v5_artifacts DROP CONSTRAINT v5_artifacts_kind_check, DROP CONSTRAINT v5_artifacts_slot_check,
 ADD CHECK(kind IN ('parse','image','caption','set','markdown')),
 ADD CHECK(CASE WHEN kind IN ('image','caption') THEN slot ~ '^[0-9a-f]{64}$' ELSE slot='root' END);
CREATE TABLE v5_captions (
 artifact_id uuid PRIMARY KEY, doc_id uuid NOT NULL, image_id uuid NOT NULL,
 prompt_digest bytea NOT NULL CHECK(octet_length(prompt_digest)=32), CHECK(image_id<>artifact_id),
 FOREIGN KEY(doc_id,artifact_id) REFERENCES v5_artifacts(doc_id,artifact_id),
 FOREIGN KEY(doc_id,image_id) REFERENCES v5_artifacts(doc_id,artifact_id)
);
CREATE INDEX ix_s6_image ON v5_captions(image_id);
CREATE TABLE v5_markdown_versions (
 artifact_id uuid PRIMARY KEY, doc_id uuid NOT NULL, parse_id uuid NOT NULL, caption_set_id uuid NOT NULL,
 UNIQUE(doc_id,artifact_id), CHECK(artifact_id<>parse_id AND artifact_id<>caption_set_id AND parse_id<>caption_set_id),
 FOREIGN KEY(doc_id,artifact_id) REFERENCES v5_artifacts(doc_id,artifact_id),
 FOREIGN KEY(doc_id,parse_id) REFERENCES v5_artifacts(doc_id,artifact_id),
 FOREIGN KEY(doc_id,caption_set_id) REFERENCES v5_artifacts(doc_id,artifact_id)
);
CREATE INDEX ix_s6_parse ON v5_markdown_versions(parse_id);
ALTER TABLE v5_versions DROP CONSTRAINT v5_versions_milestone_check, DROP CONSTRAINT v5_versions_markdown_id_check,
 ADD CHECK(milestone IN (1,2) AND (milestone=2)=(markdown_id IS NOT NULL)),
 ADD FOREIGN KEY(doc_id,markdown_id) REFERENCES v5_markdown_versions(doc_id,artifact_id);
GRANT SELECT,INSERT ON v5_captions,v5_markdown_versions TO cdp_v5_app;
GRANT INSERT ON v5_artifact_inputs TO cdp_v5_app;
GRANT UPDATE(candidate_version_id) ON kb_documents TO cdp_v5_app
"""


def upgrade():
    for statement in DDL.split(";"):
        op.execute(statement.strip())


def downgrade():
    raise RuntimeError("Restore a reconciled backup. Never revive prior leases.")

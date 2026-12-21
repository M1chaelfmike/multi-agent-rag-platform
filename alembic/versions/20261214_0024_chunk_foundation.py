"""S7.2. Add the chunk and index schema with high-stage runtime writes disabled."""

from alembic import op

revision = "20261214_0024"
down_revision = "20261214_0023"

DDL = """
ALTER TABLE v5_runs DROP CONSTRAINT v5_runs_target_check,
 DROP CONSTRAINT v5_runs_check3, DROP CONSTRAINT v5_runs_check4,
 ADD CONSTRAINT v5_runs_target_check CHECK(target BETWEEN 1 AND 4),
 ADD CONSTRAINT v5_runs_mode_check CHECK(mode IN ('initial','advance','retry')
     OR (target=2 AND mode='vlm') OR (target>=3 AND mode='rebuild')),
 ADD CONSTRAINT v5_runs_completed_mask_check CHECK(completed_mask IN (0,1,3,7,15)
     AND completed_mask < (1::bigint << target));
ALTER TABLE v5_stages DROP CONSTRAINT v5_stages_step_check,
 ADD CHECK(step IN ('parse','vlm_markdown','chunk','embedding_index'));
ALTER TABLE v5_artifacts DROP CONSTRAINT v5_artifacts_kind_check,
 ADD CHECK(kind IN ('parse','image','caption','set','markdown','build','embedding'));

CREATE TABLE v5_chunk_builds (
 build_id uuid PRIMARY KEY, doc_id uuid NOT NULL, markdown_id uuid NOT NULL,
 strategy_rev text NOT NULL, params_hash bytea NOT NULL CHECK(octet_length(params_hash)=32),
 count bigint NOT NULL CHECK(count>=0), CHECK(build_id<>markdown_id),
 UNIQUE(doc_id,build_id), UNIQUE(doc_id,markdown_id,build_id),
 FOREIGN KEY(doc_id,build_id) REFERENCES v5_artifacts(doc_id,artifact_id),
 FOREIGN KEY(doc_id,markdown_id) REFERENCES v5_markdown_versions(doc_id,artifact_id)
);
CREATE INDEX ix_s7_build_params ON v5_chunk_builds(markdown_id,params_hash);
CREATE TABLE v5_chunks (
 chunk_id uuid PRIMARY KEY, build_id uuid NOT NULL REFERENCES v5_chunk_builds ON DELETE CASCADE,
 seq bigint NOT NULL CHECK(seq>=0), sha bytea NOT NULL CHECK(octet_length(sha)=32), text text NOT NULL,
 span jsonb NOT NULL CHECK(jsonb_typeof(span)='object'),
 metadata_rev bigint NOT NULL CHECK(metadata_rev>=0),
 metadata jsonb NOT NULL CHECK(jsonb_typeof(metadata)='object'),
 UNIQUE(build_id,seq)
);
CREATE INDEX ix_s7_chunk_sha ON v5_chunks(build_id,sha);
CREATE TABLE v5_embeddings (
 embedding_id uuid PRIMARY KEY, doc_id uuid NOT NULL, build_id uuid NOT NULL,
 model_rev text NOT NULL, dim bigint NOT NULL CHECK(dim>0),
 manifest_sha bytea NOT NULL CHECK(octet_length(manifest_sha)=32), CHECK(embedding_id<>build_id),
 UNIQUE(doc_id,build_id,embedding_id),
 FOREIGN KEY(doc_id,embedding_id) REFERENCES v5_artifacts(doc_id,artifact_id),
 FOREIGN KEY(doc_id,build_id) REFERENCES v5_chunk_builds(doc_id,build_id)
);
CREATE INDEX ix_s7_embedding_model ON v5_embeddings(build_id,model_rev);
CREATE TABLE v5_index_versions (
 index_id uuid PRIMARY KEY, kb_id uuid NOT NULL, doc_id uuid NOT NULL,
 build_id uuid NOT NULL, embedding_id uuid NOT NULL,
 generation bigint NOT NULL CHECK(generation>0), binding_rev bigint NOT NULL CHECK(binding_rev>=0),
 space_generation bigint NOT NULL CHECK(space_generation>0), scope text NOT NULL UNIQUE,
 fp bytea NOT NULL CHECK(octet_length(fp)=32), metadata_rev bigint NOT NULL CHECK(metadata_rev>=0),
 dense_id uuid NOT NULL UNIQUE REFERENCES stored_objects(object_id),
 lexical_ref uuid UNIQUE REFERENCES stored_objects(object_id),
 state text NOT NULL CHECK(state IN ('staging','ready','retired','purged')),
 CHECK(state<>'ready' OR lexical_ref IS NOT NULL), CHECK(dense_id<>lexical_ref),
 UNIQUE(doc_id,generation), UNIQUE(doc_id,build_id,embedding_id,index_id),
 FOREIGN KEY(kb_id,doc_id) REFERENCES kb_documents(kb_id,kb_document_id),
 FOREIGN KEY(doc_id,build_id,embedding_id) REFERENCES v5_embeddings(doc_id,build_id,embedding_id)
);
CREATE INDEX ix_s7_index_state ON v5_index_versions(kb_id,state,generation);
ALTER TABLE v5_versions DROP CONSTRAINT v5_versions_check,
 DROP CONSTRAINT v5_versions_build_id_check, DROP CONSTRAINT v5_versions_embedding_id_check,
 DROP CONSTRAINT v5_versions_index_id_check,
 ADD CONSTRAINT v5_versions_milestone_check CHECK(milestone BETWEEN 1 AND 4),
 ADD CONSTRAINT v5_versions_markdown_id_check CHECK((milestone>=2)=(markdown_id IS NOT NULL)),
 ADD CONSTRAINT v5_versions_build_id_check CHECK((milestone>=3)=(build_id IS NOT NULL)),
 ADD CONSTRAINT v5_versions_embedding_id_check CHECK((milestone=4)=(embedding_id IS NOT NULL)),
 ADD CONSTRAINT v5_versions_index_id_check CHECK((milestone=4)=(index_id IS NOT NULL)),
 ADD FOREIGN KEY(doc_id,markdown_id,build_id) REFERENCES v5_chunk_builds(doc_id,markdown_id,build_id),
 ADD FOREIGN KEY(doc_id,build_id,embedding_id,index_id)
     REFERENCES v5_index_versions(doc_id,build_id,embedding_id,index_id);
ALTER TABLE pins DROP CONSTRAINT pins_index_id_check,
 ADD FOREIGN KEY(index_id) REFERENCES v5_index_versions(index_id);

REVOKE ALL ON v5_chunk_builds,v5_chunks,v5_embeddings,v5_index_versions FROM PUBLIC,cdp_v5_app
"""

# Preserve access to existing rows and grants while limiting their write scope.
LOW_RUN = "r.target<=2"
LOW_STAGE = """s.step IN ('parse','vlm_markdown') AND EXISTS (
    SELECT FROM public.v5_runs r WHERE r.run_id=s.run_id AND r.target<=2)"""
LOW_ARTIFACT = """a.kind IN ('parse','image','caption','set','markdown') AND EXISTS (
    SELECT FROM public.v5_stages s WHERE s.stage_id=a.producer_id AND """ + LOW_STAGE + ")"


def references_low(table, alias, key, ref, condition):
    # Foreign keys retain responsibility for missing and cross-document IDs.
    return f"NOT EXISTS (SELECT FROM public.{table} {alias} WHERE {alias}.{key}={ref} AND NOT ({condition}))"


def restrict_writes(table, condition, *, update=False):
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"CREATE POLICY s72_read ON {table} FOR SELECT TO cdp_v5_app USING (true)")
    op.execute(f"CREATE POLICY s72_insert ON {table} FOR INSERT TO cdp_v5_app WITH CHECK ({condition})")
    if update:
        op.execute(f"CREATE POLICY s72_update ON {table} FOR UPDATE TO cdp_v5_app USING ({condition})")


def restrict_existing_grants():
    parent = references_low("v5_runs", "r", "run_id", "v5_runs.parent_id", LOW_RUN)
    restrict_writes("v5_runs", f"target<=2 AND {parent}", update=True)
    run = references_low("v5_runs", "r", "run_id", "v5_stages.run_id", LOW_RUN)
    restrict_writes("v5_stages", f"step IN ('parse','vlm_markdown') AND {run}", update=True)
    stage = references_low("v5_stages", "s", "stage_id", "v5_artifacts.producer_id", LOW_STAGE)
    restrict_writes("v5_artifacts", f"kind IN ('parse','image','caption','set','markdown') AND {stage}")
    run = references_low("v5_runs", "r", "run_id", "v5_versions.run_id", LOW_RUN)
    parse = references_low("v5_artifacts", "a", "artifact_id", "v5_versions.parse_id", LOW_ARTIFACT)
    markdown = references_low("v5_artifacts", "a", "artifact_id", "v5_versions.markdown_id", LOW_ARTIFACT)
    restrict_writes("v5_versions", f"milestone<=2 AND {run} AND {parse} AND {markdown}", update=True)

    for table, columns in (
        ("v5_stage_artifacts", ("artifact_id",)),
        ("v5_artifact_inputs", ("child_id", "parent_id")),
        ("v5_markdown_versions", ("artifact_id", "parse_id", "caption_set_id")),
        ("v5_captions", ("artifact_id", "image_id")),
    ):
        checks = [references_low("v5_artifacts", "a", "artifact_id", f"{table}.{col}", LOW_ARTIFACT)
                  for col in columns]
        if table == "v5_stage_artifacts":
            checks.append(references_low("v5_stages", "s", "stage_id", f"{table}.stage_id", LOW_STAGE))
        restrict_writes(table, " AND ".join(checks))

    stage = references_low("v5_stages", "s", "stage_id", "v5_attempts.stage_id", LOW_STAGE)
    restrict_writes("v5_attempts", stage, update=True)
    attempt = references_low("v5_attempts", "a", "attempt_id", "stored_objects.attempt_id",
                             references_low("v5_stages", "s", "stage_id", "a.stage_id", LOW_STAGE))
    restrict_writes("stored_objects", attempt, update=True)

    run = references_low("v5_runs", "r", "run_id", "pins.run_id", LOW_RUN)
    version = references_low("v5_versions", "v", "version_id", "pins.version_id",
                             "v.milestone<=2 AND " +
                             references_low("v5_runs", "r", "run_id", "v.run_id", LOW_RUN))
    artifact = references_low("v5_artifacts", "a", "artifact_id", "pins.artifact_id", LOW_ARTIFACT)
    restrict_writes("pins", f"index_id IS NULL AND {run} AND {version} AND {artifact}", update=True)


def install_identity_guards():
    op.execute("""
        CREATE FUNCTION s72_artifact_kind() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog, public AS $$
        DECLARE av_id uuid;
        BEGIN
            IF TG_TABLE_NAME = 'v5_artifacts' THEN
                IF OLD.kind IS DISTINCT FROM NEW.kind AND
                   (OLD.kind IN ('build','embedding') OR NEW.kind IN ('build','embedding')) THEN
                    RAISE EXCEPTION 'S7 artifact kinds are immutable' USING ERRCODE = '23514';
                END IF;
                RETURN NEW;
            END IF;
            IF TG_TABLE_NAME = 'v5_chunk_builds' THEN
                av_id := NEW.build_id;
            ELSE
                av_id := NEW.embedding_id;
            END IF;
            IF NOT EXISTS (SELECT FROM public.v5_artifacts
                WHERE doc_id=NEW.doc_id AND artifact_id=av_id AND kind=TG_ARGV[0]) THEN
                RAISE EXCEPTION 'Invalid S7 artifact identity' USING ERRCODE = '23503';
            END IF;
            RETURN NEW;
        END;
        $$
    """)
    for table, key, kind in (("v5_chunk_builds", "build_id", "build"), ("v5_embeddings", "embedding_id", "embedding")):
        op.execute(f"CREATE TRIGGER s72_artifact_kind BEFORE INSERT OR UPDATE OF doc_id,{key} ON {table} "
                   f"FOR EACH ROW EXECUTE FUNCTION s72_artifact_kind('{kind}')")
    op.execute("CREATE TRIGGER s72_artifact_kind BEFORE UPDATE OF kind ON v5_artifacts "
               "FOR EACH ROW EXECUTE FUNCTION s72_artifact_kind()")
    op.execute("""
        CREATE FUNCTION s72_document_pointers() RETURNS trigger
        LANGUAGE plpgsql SET search_path = pg_catalog, public AS $$
        BEGIN
            IF current_user <> 'cdp_v5_app' THEN
                RETURN NEW;
            END IF;
            IF (NEW.retrieval_version_id IS NOT NULL AND
                    (TG_OP='INSERT' OR NEW.retrieval_version_id IS DISTINCT FROM OLD.retrieval_version_id))
                OR ((TG_OP='INSERT' OR NEW.target_run_id IS DISTINCT FROM OLD.target_run_id)
                    AND EXISTS (SELECT FROM public.v5_runs
                                WHERE run_id=NEW.target_run_id AND target>2))
                OR EXISTS (
                    SELECT FROM public.v5_versions v JOIN public.v5_runs r USING(run_id)
                    WHERE (v.milestone>2 OR r.target>2) AND (
                        (v.version_id=NEW.display_version_id AND
                            (TG_OP='INSERT' OR NEW.display_version_id IS DISTINCT FROM OLD.display_version_id))
                        OR (v.version_id=NEW.candidate_version_id AND
                            (TG_OP='INSERT' OR NEW.candidate_version_id IS DISTINCT FROM OLD.candidate_version_id))
                    )
                ) THEN
                RAISE EXCEPTION 'S7 publication is disabled for the application role' USING ERRCODE = '42501';
            END IF;
            RETURN NEW;
        END;
        $$
    """)
    op.execute("CREATE TRIGGER s72_document_pointers BEFORE INSERT OR "
               "UPDATE OF target_run_id,display_version_id,candidate_version_id,retrieval_version_id ON kb_documents "
               "FOR EACH ROW EXECUTE FUNCTION s72_document_pointers()")
    op.execute("REVOKE ALL ON FUNCTION s72_artifact_kind(),s72_document_pointers() FROM PUBLIC,cdp_v5_app")


def upgrade():
    for statement in DDL.split(";"):
        op.execute(statement.strip())
    restrict_existing_grants()
    install_identity_guards()


def downgrade():
    raise RuntimeError("Restore a reconciled backup. Never revive prior leases.")

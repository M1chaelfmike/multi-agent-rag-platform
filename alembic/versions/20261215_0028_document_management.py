"""S7.8 independent documents, shared KB bindings and resumable full deletion."""

from alembic import op


revision = "20261215_0028"
down_revision = "20261215_0027"
branch_labels = None
depends_on = None


DDL = """
CREATE TABLE v5_documents (
 document_id uuid PRIMARY KEY,
 processing_doc_id uuid NOT NULL UNIQUE,
 owner_id uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT,
 name text NOT NULL CHECK(char_length(btrim(name)) BETWEEN 1 AND 512),
 extension text NOT NULL CHECK(extension IN ('pdf','md')),
 mime_type text NOT NULL CHECK(mime_type IN ('application/pdf','text/markdown')),
 size_bytes bigint NOT NULL CHECK(size_bytes>=0),
 sha256 bytea NOT NULL CHECK(octet_length(sha256)=32),
 latest_source_revision bigint NOT NULL CHECK(latest_source_revision>0),
 current_source_version_id uuid,
 state text NOT NULL DEFAULT 'active' CHECK(state IN ('active','deleting','deleted')),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 rev bigint NOT NULL DEFAULT 0 CHECK(rev>=0),
 FOREIGN KEY(processing_doc_id) REFERENCES kb_documents(kb_document_id) ON DELETE RESTRICT
);
CREATE INDEX ix_s78_documents_owner_state ON v5_documents(owner_id,state,updated_at DESC);

CREATE TABLE v5_document_source_versions (
 source_version_id uuid PRIMARY KEY,
 document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE RESTRICT,
 revision bigint NOT NULL CHECK(revision>0),
 content_id uuid NOT NULL REFERENCES contents(content_id) ON DELETE RESTRICT,
 filename text NOT NULL CHECK(char_length(btrim(filename)) BETWEEN 1 AND 512),
 extension text NOT NULL CHECK(extension IN ('pdf','md')),
 mime_type text NOT NULL CHECK(mime_type IN ('application/pdf','text/markdown')),
 size_bytes bigint NOT NULL CHECK(size_bytes>=0),
 sha256 bytea NOT NULL CHECK(octet_length(sha256)=32),
 state text NOT NULL DEFAULT 'active' CHECK(state IN ('active','deleted')),
 created_by uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT,
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 UNIQUE(document_id,revision),
 UNIQUE(document_id,source_version_id)
);
ALTER TABLE v5_documents ADD FOREIGN KEY(document_id,current_source_version_id)
 REFERENCES v5_document_source_versions(document_id,source_version_id) ON DELETE RESTRICT;
CREATE INDEX ix_s78_source_document ON v5_document_source_versions(document_id,revision DESC);

CREATE TABLE v5_document_kb_links (
 document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE RESTRICT,
 kb_id uuid NOT NULL REFERENCES v5_knowledge_bases(kb_id) ON DELETE RESTRICT,
 added_by uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT,
 state text NOT NULL DEFAULT 'active' CHECK(state IN ('active','removing')),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(document_id,kb_id)
);
CREATE INDEX ix_s78_document_kb_links_kb ON v5_document_kb_links(kb_id,document_id);

CREATE TABLE v5_document_markdown_versions (
 document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE RESTRICT,
 source_version_id uuid NOT NULL,
 markdown_id uuid NOT NULL REFERENCES v5_markdown_versions(artifact_id) ON DELETE RESTRICT,
 pipeline_run_id uuid REFERENCES v5_runs(run_id) ON DELETE RESTRICT,
 markdown_kind text NOT NULL CHECK(markdown_kind IN ('mineru','direct_md')),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(source_version_id,markdown_id),
 FOREIGN KEY(document_id,source_version_id)
  REFERENCES v5_document_source_versions(document_id,source_version_id) ON DELETE RESTRICT
);
CREATE INDEX ix_s78_document_markdown_document ON v5_document_markdown_versions(document_id,created_at DESC);

CREATE TABLE v5_document_processing_entries (
 entry_id uuid PRIMARY KEY,
 document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE RESTRICT,
 source_version_id uuid,
 kind text NOT NULL CHECK(kind IN ('upload','replace','retry','bulk_update','config_change')),
 request_key text NOT NULL CHECK(char_length(request_key) BETWEEN 1 AND 256),
 state text NOT NULL CHECK(state IN ('queued','running','partial_failed','failed','succeeded','cancelled')),
 details jsonb NOT NULL DEFAULT '{}'::jsonb CHECK(jsonb_typeof(details)='object'),
 requested_by uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT,
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 UNIQUE(document_id,request_key),
 FOREIGN KEY(document_id,source_version_id)
  REFERENCES v5_document_source_versions(document_id,source_version_id) ON DELETE RESTRICT
);
CREATE INDEX ix_s78_processing_entries_document ON v5_document_processing_entries(document_id,created_at DESC);

CREATE TABLE v5_document_update_jobs (
 job_id uuid PRIMARY KEY,
 document_id uuid NOT NULL REFERENCES v5_documents(document_id) ON DELETE RESTRICT,
 entry_id uuid NOT NULL REFERENCES v5_document_processing_entries(entry_id) ON DELETE RESTRICT,
 source_version_id uuid NOT NULL,
 dispatch_key text NOT NULL CHECK(char_length(dispatch_key) BETWEEN 1 AND 256),
 missing jsonb NOT NULL DEFAULT '[]'::jsonb CHECK(jsonb_typeof(missing)='array'),
 state text NOT NULL CHECK(state IN ('queued','running','succeeded','failed')),
 last_error text,
 requested_by uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT,
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 started_at timestamptz,
 finished_at timestamptz,
 UNIQUE(document_id,dispatch_key),
 FOREIGN KEY(document_id,source_version_id)
  REFERENCES v5_document_source_versions(document_id,source_version_id) ON DELETE RESTRICT
);
CREATE UNIQUE INDEX uq_s78_one_active_update ON v5_document_update_jobs(document_id)
 WHERE state IN ('queued','running');
CREATE INDEX ix_s78_update_jobs_state ON v5_document_update_jobs(state,created_at);

ALTER TABLE v5_runs ADD COLUMN source_version_id uuid;
ALTER TABLE v5_runs ADD FOREIGN KEY(doc_id,source_version_id)
 REFERENCES v5_document_source_versions(document_id,source_version_id)
 ON DELETE RESTRICT;

CREATE TABLE v5_document_deletions (
 job_id uuid PRIMARY KEY,
 document_id uuid NOT NULL UNIQUE REFERENCES v5_documents(document_id) ON DELETE RESTRICT,
 actor_id uuid NOT NULL REFERENCES principals(principal_id) ON DELETE RESTRICT,
 state text NOT NULL CHECK(state IN (
  'hiding','repointing','external','metadata','verified','failed')),
 last_error text,
 attempt integer NOT NULL DEFAULT 0 CHECK(attempt>=0),
 plan jsonb NOT NULL DEFAULT '{}'::jsonb CHECK(jsonb_typeof(plan)='object'),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 finished_at timestamptz
);

CREATE TABLE v5_document_deletion_resources (
 job_id uuid NOT NULL REFERENCES v5_document_deletions(job_id) ON DELETE RESTRICT,
 stored_object_id uuid NOT NULL,
 backend text NOT NULL,
 object_key text NOT NULL,
 object_version text NOT NULL,
 checksum bytea NOT NULL CHECK(octet_length(checksum)=32),
 shared boolean NOT NULL,
 state text NOT NULL CHECK(state IN ('pending','verified','shared')),
 proof jsonb NOT NULL DEFAULT '{}'::jsonb CHECK(jsonb_typeof(proof)='object'),
 verified_at timestamptz,
 PRIMARY KEY(job_id,stored_object_id)
);

CREATE TABLE v5_document_deletion_versions (
 job_id uuid NOT NULL REFERENCES v5_document_deletions(job_id) ON DELETE RESTRICT,
 index_version_id uuid NOT NULL,
 stored_object_id uuid NOT NULL,
 state text NOT NULL CHECK(state IN ('pending','binding_removed')),
 verified_at timestamptz,
 PRIMARY KEY(job_id,index_version_id,stored_object_id)
);

CREATE INDEX ix_s78_deletion_versions_version ON v5_document_deletion_versions(index_version_id,stored_object_id);

CREATE FUNCTION s78_document_scope(kb uuid, doc uuid) RETURNS boolean
LANGUAGE sql STABLE SET search_path=pg_catalog,public AS $$
 SELECT EXISTS(SELECT 1 FROM public.kb_documents d
                WHERE d.kb_document_id=doc AND d.kb_id=kb)
     OR EXISTS(SELECT 1 FROM public.v5_documents d
                JOIN public.v5_document_kb_links l ON l.document_id=d.document_id
                WHERE d.processing_doc_id=doc AND d.state='active'
                  AND l.kb_id=kb AND l.state='active')
$$;

CREATE FUNCTION s78_binding_scope_guard() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
BEGIN
 IF NOT public.s78_document_scope(NEW.kb_id,NEW.doc_id) THEN
  RAISE EXCEPTION 'IndexVersion resource is outside the document KB links' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END;
$$;

ALTER TABLE v5_index_version_resources
 DROP CONSTRAINT v5_index_version_resources_kb_id_doc_id_fkey;
ALTER TABLE v5_index_version_resources
 ADD CONSTRAINT fk_s78_index_resource_doc
 FOREIGN KEY(doc_id) REFERENCES kb_documents(kb_document_id) ON DELETE RESTRICT;
ALTER TABLE v5_index_version_resources
 ADD CONSTRAINT fk_s78_index_resource_kb
 FOREIGN KEY(kb_id) REFERENCES v5_knowledge_bases(kb_id) ON DELETE RESTRICT;
CREATE TRIGGER s78_binding_scope_guard BEFORE INSERT OR UPDATE OF kb_id,doc_id
 ON v5_index_version_resources FOR EACH ROW EXECUTE FUNCTION s78_binding_scope_guard();

CREATE OR REPLACE FUNCTION s76_binding_immutable() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
DECLARE job uuid;
BEGIN
 IF TG_OP='DELETE' THEN
  job := nullif(current_setting('cdp.s78_purge',true),'')::uuid;
  IF job IS NOT NULL AND EXISTS(
   SELECT 1 FROM public.v5_document_deletion_versions v
    JOIN public.v5_document_deletions d USING(job_id)
    JOIN public.v5_documents doc ON doc.document_id=d.document_id
    WHERE v.job_id=job AND v.index_version_id=OLD.index_version_id
      AND v.stored_object_id=OLD.stored_object_id
      AND d.state='metadata' AND doc.processing_doc_id=OLD.doc_id
  ) AND NOT EXISTS(
   SELECT 1 FROM public.v5_index_version_resources r
    WHERE r.index_version_id=OLD.index_version_id AND r.doc_id<>OLD.doc_id
  ) THEN
   UPDATE public.v5_document_deletion_versions
      SET state='binding_removed',verified_at=clock_timestamp()
    WHERE job_id=job AND index_version_id=OLD.index_version_id
      AND stored_object_id=OLD.stored_object_id;
   RETURN OLD;
  END IF;
 END IF;
 RAISE EXCEPTION 'IndexVersion resource bindings are immutable' USING ERRCODE='23514';
END;
$$;

CREATE OR REPLACE FUNCTION s76_index_version_guard() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
DECLARE job uuid;
BEGIN
 IF TG_OP='DELETE' THEN
  job := nullif(current_setting('cdp.s78_purge',true),'')::uuid;
  IF job IS NOT NULL AND EXISTS(
   SELECT 1 FROM public.v5_document_deletion_versions v
    JOIN public.v5_document_deletions d USING(job_id)
    WHERE v.job_id=job AND v.index_version_id=OLD.index_version_id AND d.state='metadata'
  ) AND NOT EXISTS(
   SELECT 1 FROM public.v5_index_version_resources r
    WHERE r.index_version_id=OLD.index_version_id
  ) AND NOT EXISTS(
   SELECT 1 FROM public.v5_index_current_versions c
    WHERE c.index_version_id=OLD.index_version_id
  ) THEN
   RETURN OLD;
  END IF;
  RAISE EXCEPTION 'IndexVersion history is retained' USING ERRCODE='23514';
 END IF;
 IF ROW(NEW.index_version_id,NEW.scope_id,NEW.kb_id,NEW.generation,
        NEW.request_key,NEW.request_digest,NEW.model_identity,NEW.vector_space,
        NEW.vector_space_id,NEW.binding_rev,NEW.dimension,NEW.metric,
        NEW.target_space,NEW.created_at)
    IS DISTINCT FROM
    ROW(OLD.index_version_id,OLD.scope_id,OLD.kb_id,OLD.generation,
        OLD.request_key,OLD.request_digest,OLD.model_identity,OLD.vector_space,
        OLD.vector_space_id,OLD.binding_rev,OLD.dimension,OLD.metric,
        OLD.target_space,OLD.created_at) THEN
  RAISE EXCEPTION 'IndexVersion identity is immutable' USING ERRCODE='23514';
 END IF;
 IF NEW.state IS DISTINCT FROM OLD.state AND NOT (
     (OLD.state='building' AND NEW.state IN ('ready','failed')) OR
     (OLD.state='ready' AND NEW.state IN ('current','failed')) OR
     (OLD.state='current' AND NEW.state='historical') OR
     (OLD.state='historical' AND NEW.state='current')
 ) THEN
  RAISE EXCEPTION 'invalid IndexVersion state transition' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END;
$$;

CREATE FUNCTION s78_purge_document(job uuid) RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog,public AS $$
DECLARE
 target public.v5_documents%ROWTYPE;
 source_content_ids uuid[];
 before_counts jsonb;
BEGIN
 SELECT d.* INTO target FROM public.v5_document_deletions j
  JOIN public.v5_documents d ON d.document_id=j.document_id
 WHERE j.job_id=job AND j.state='metadata' FOR UPDATE;
 IF NOT FOUND THEN
  RAISE EXCEPTION 'document deletion job is not ready for metadata purge' USING ERRCODE='23514';
 END IF;
 IF EXISTS(SELECT 1 FROM public.v5_document_deletion_resources r
            WHERE r.job_id=job AND r.state='pending') THEN
  RAISE EXCEPTION 'external resource cleanup is incomplete' USING ERRCODE='23514';
 END IF;
 SELECT COALESCE(array_agg(content_id),'{}') INTO source_content_ids
   FROM public.v5_document_source_versions WHERE document_id=target.document_id;

 PERFORM set_config('cdp.s78_purge',job::text,true);
 DELETE FROM public.pins p
  WHERE p.doc_id=target.processing_doc_id
     OR p.run_id IN (SELECT run_id FROM public.v5_runs WHERE doc_id=target.processing_doc_id)
     OR p.artifact_id IN (SELECT artifact_id FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id)
     OR p.index_id IN (SELECT index_id FROM public.v5_index_versions WHERE doc_id=target.processing_doc_id);
 DELETE FROM public.v5_artifact_inputs
  WHERE child_id IN (SELECT artifact_id FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id)
     OR parent_id IN (SELECT artifact_id FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id);
 DELETE FROM public.v5_stage_artifacts WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_versions WHERE doc_id=target.processing_doc_id;

 DELETE FROM public.v5_index_version_resources r
  USING public.v5_document_deletion_versions v
 WHERE v.job_id=job AND v.index_version_id=r.index_version_id
   AND v.stored_object_id=r.stored_object_id AND r.doc_id=target.processing_doc_id;

 DELETE FROM public.v5_index_current_versions c
  USING public.v5_document_deletion_versions v
 WHERE v.job_id=job AND c.index_version_id=v.index_version_id
   AND NOT EXISTS(
    SELECT 1 FROM public.v5_index_version_resources r
     WHERE r.index_version_id=c.index_version_id
   );
 UPDATE public.v5_dense_index_versions iv SET state='historical',activated_at=COALESCE(activated_at,clock_timestamp())
  FROM public.v5_document_deletion_versions v
 WHERE v.job_id=job AND iv.index_version_id=v.index_version_id AND iv.state='current'
   AND NOT EXISTS(SELECT 1 FROM public.v5_index_current_versions c WHERE c.index_version_id=iv.index_version_id);
 DELETE FROM public.v5_dense_index_versions iv
  USING public.v5_document_deletion_versions v
 WHERE v.job_id=job AND iv.index_version_id=v.index_version_id
   AND NOT EXISTS(SELECT 1 FROM public.v5_index_version_resources r WHERE r.index_version_id=iv.index_version_id)
   AND NOT EXISTS(SELECT 1 FROM public.v5_index_current_versions c WHERE c.index_version_id=iv.index_version_id);

 DELETE FROM public.v5_index_versions WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_chunks c USING public.v5_chunk_builds b
  WHERE c.build_id=b.build_id AND b.doc_id=target.processing_doc_id;
 DELETE FROM public.v5_embeddings WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_chunk_builds WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_markdown_versions WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_captions WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id;

 UPDATE public.v5_stages SET state='cancelled',current_attempt_id=NULL,winner_id=NULL,
  rev=rev+1 WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_dependencies d USING public.v5_stages s
  WHERE (d.stage_id=s.stage_id OR d.prerequisite_id=s.stage_id)
    AND s.doc_id=target.processing_doc_id;
 DELETE FROM public.v5_attempts WHERE run_id IN
  (SELECT run_id FROM public.v5_runs WHERE doc_id=target.processing_doc_id);
 DELETE FROM public.v5_stages WHERE doc_id=target.processing_doc_id;
 UPDATE public.v5_runs SET parent_id=NULL WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_runs WHERE doc_id=target.processing_doc_id;

 DELETE FROM public.v5_document_update_jobs WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_processing_entries WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_markdown_versions WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_kb_links WHERE document_id=target.document_id;
 DELETE FROM public.resource_grants WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.occurrences WHERE doc_id=target.processing_doc_id;

 UPDATE public.v5_documents SET current_source_version_id=NULL WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_source_versions s
  WHERE s.document_id=target.document_id;
 DELETE FROM public.v5_documents d
  WHERE d.document_id=target.document_id;
 DELETE FROM public.kb_documents WHERE kb_document_id=target.processing_doc_id;

 DELETE FROM public.contents c
  WHERE NOT EXISTS(SELECT 1 FROM public.assets a WHERE a.content_id=c.content_id)
    AND NOT EXISTS(SELECT 1 FROM public.kb_documents d WHERE d.content_id=c.content_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_document_source_versions s WHERE s.content_id=c.content_id)
    AND c.content_id=ANY(source_content_ids)
    AND NOT EXISTS(SELECT 1 FROM public.cleanups x WHERE x.object_id=c.object_id);

 DELETE FROM public.stored_objects o
  WHERE o.object_id IN (SELECT stored_object_id FROM public.v5_document_deletion_resources WHERE job_id=job)
    AND o.state='gone'
    AND NOT EXISTS(SELECT 1 FROM public.contents c WHERE c.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_artifacts a WHERE a.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_index_version_resources r WHERE r.stored_object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.pins p WHERE p.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.cleanups x WHERE x.object_id=o.object_id);

 UPDATE public.v5_document_deletions SET state='verified',finished_at=clock_timestamp(),
  updated_at=clock_timestamp(),last_error=NULL WHERE job_id=job;
 SELECT jsonb_object_agg(name,count) INTO before_counts FROM (VALUES
  ('documents',(SELECT count(*) FROM public.v5_documents WHERE document_id=target.document_id)),
  ('source_versions',(SELECT count(*) FROM public.v5_document_source_versions WHERE document_id=target.document_id)),
  ('processing_runs',(SELECT count(*) FROM public.v5_runs WHERE doc_id=target.processing_doc_id)),
  ('index_bindings',(SELECT count(*) FROM public.v5_index_version_resources WHERE doc_id=target.processing_doc_id))
 ) q(name,count);
 IF EXISTS(SELECT 1 FROM jsonb_each_text(before_counts) e WHERE e.value <> '0') THEN
  RAISE EXCEPTION 'document metadata remains' USING ERRCODE='23514';
 END IF;
 RETURN before_counts;
END;
$$;

REVOKE ALL ON FUNCTION s78_document_scope(uuid,uuid),
 s78_binding_scope_guard(),s78_purge_document(uuid) FROM PUBLIC,cdp_v5_app;
GRANT EXECUTE ON FUNCTION s78_purge_document(uuid) TO cdp_v5_app;

GRANT SELECT ON v5_documents,v5_document_source_versions,v5_document_kb_links,
 v5_document_markdown_versions,v5_document_processing_entries,v5_document_update_jobs,
 v5_document_deletions,v5_document_deletion_resources,v5_document_deletion_versions TO cdp_v5_app;
GRANT INSERT ON v5_documents,v5_document_source_versions,v5_document_kb_links,
 v5_document_markdown_versions,v5_document_processing_entries,v5_document_update_jobs,
 v5_document_deletions,v5_document_deletion_resources,v5_document_deletion_versions TO cdp_v5_app;
GRANT UPDATE(
 state,current_source_version_id,name,extension,mime_type,size_bytes,sha256,
 latest_source_revision,updated_at,rev
) ON v5_documents TO cdp_v5_app;
GRANT UPDATE(state) ON v5_document_source_versions,v5_document_kb_links TO cdp_v5_app;
GRANT UPDATE(state,updated_at,details) ON v5_document_processing_entries TO cdp_v5_app;
GRANT UPDATE(state,last_error,started_at,finished_at,missing) ON v5_document_update_jobs TO cdp_v5_app;
GRANT UPDATE(state,last_error,attempt,plan,updated_at,finished_at) ON v5_document_deletions TO cdp_v5_app;
GRANT UPDATE(state,proof,verified_at) ON v5_document_deletion_resources TO cdp_v5_app;
GRANT UPDATE(state,verified_at) ON v5_document_deletion_versions TO cdp_v5_app;
GRANT UPDATE(state,rev) ON stored_objects TO cdp_v5_app;
GRANT UPDATE(content_id,name) ON kb_documents TO cdp_v5_app;
GRANT SELECT ON v5_chunk_builds,v5_chunks,v5_embeddings,v5_index_versions TO cdp_v5_app;
"""


def _statements(script):
    """Split ordinary DDL without cutting PL/pgSQL bodies at inner semicolons."""
    result, current = [], []
    dollar = False
    index = 0
    while index < len(script):
        if script[index:index + 2] == "$$":
            current.append("$$")
            dollar = not dollar
            index += 2
            continue
        character = script[index]
        if character == ";" and not dollar:
            statement = "".join(current).strip()
            if statement:
                result.append(statement)
            current = []
        else:
            current.append(character)
        index += 1
    statement = "".join(current).strip()
    if statement:
        result.append(statement)
    return result


def upgrade():
    for statement in _statements(DDL):
        op.execute(statement)


def downgrade():
    raise RuntimeError("S7.8 document lineage is retained; restore a reconciled backup.")

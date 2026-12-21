"""S7.8 completion. Make full document deletion recoverable and idempotent."""

from alembic import op


revision = "20261215_0030"
down_revision = "20261215_0029"
branch_labels = None
depends_on = None


DDL = r"""
ALTER TABLE v5_document_source_versions ADD COLUMN processing_doc_id uuid;
UPDATE v5_document_source_versions s
   SET processing_doc_id=v.processing_doc_id
  FROM v5_documents v
 WHERE v.document_id=s.document_id;
ALTER TABLE v5_document_source_versions ALTER COLUMN processing_doc_id SET NOT NULL;
ALTER TABLE v5_document_source_versions
 ADD CONSTRAINT fk_s78_source_processing_document
 FOREIGN KEY(processing_doc_id) REFERENCES kb_documents(kb_document_id) ON DELETE RESTRICT;
ALTER TABLE v5_document_source_versions
 ADD CONSTRAINT uq_s78_source_processing_version
 UNIQUE(processing_doc_id,source_version_id);
ALTER TABLE v5_runs DROP CONSTRAINT v5_runs_doc_id_source_version_id_fkey;
ALTER TABLE v5_runs ADD CONSTRAINT fk_s78_run_source_version
 FOREIGN KEY(doc_id,source_version_id)
 REFERENCES v5_document_source_versions(processing_doc_id,source_version_id)
 ON DELETE RESTRICT;

ALTER TABLE v5_document_deletions
 DROP CONSTRAINT v5_document_deletions_document_id_fkey;

CREATE OR REPLACE FUNCTION s76_binding_immutable() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
DECLARE job uuid;
BEGIN
 IF TG_OP='DELETE' THEN
  job := nullif(current_setting('cdp.s78_purge',true),'')::uuid;
  IF job IS NOT NULL AND current_user='cdp_v5_migrator' AND EXISTS(
   SELECT 1 FROM public.v5_document_deletion_versions v
    JOIN public.v5_document_deletions d USING(job_id)
    JOIN public.v5_documents doc ON doc.document_id=d.document_id
    JOIN public.v5_dense_index_versions iv ON iv.index_version_id=v.index_version_id
    WHERE v.job_id=job AND v.index_version_id=OLD.index_version_id
      AND v.stored_object_id=OLD.stored_object_id
      AND d.state='metadata' AND doc.processing_doc_id=OLD.doc_id
      AND iv.state<>'current'
      AND NOT EXISTS(
       SELECT 1 FROM public.v5_index_current_versions c
        WHERE c.index_version_id=OLD.index_version_id
      )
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

CREATE OR REPLACE FUNCTION s78_purge_document(job uuid) RETURNS jsonb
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
 IF EXISTS(
  SELECT 1 FROM public.v5_index_version_resources r
   WHERE r.doc_id=target.processing_doc_id
     AND NOT EXISTS(
       SELECT 1 FROM public.v5_document_deletion_versions v
        WHERE v.job_id=job AND v.index_version_id=r.index_version_id
          AND v.stored_object_id=r.stored_object_id
     )
 ) THEN
  RAISE EXCEPTION 'document deletion lineage is incomplete' USING ERRCODE='23514';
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
 DELETE FROM public.v5_document_markdown_versions WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_update_jobs WHERE document_id=target.document_id;

 DELETE FROM public.v5_index_current_versions c
  USING public.v5_document_deletion_versions v
 WHERE v.job_id=job AND c.index_version_id=v.index_version_id
   AND NOT EXISTS(
    SELECT 1 FROM public.v5_index_version_resources r
     WHERE r.index_version_id=c.index_version_id
       AND r.doc_id<>target.processing_doc_id
   );
 UPDATE public.v5_dense_index_versions iv SET state='historical',
  activated_at=COALESCE(activated_at,clock_timestamp())
  FROM public.v5_document_deletion_versions v
 WHERE v.job_id=job AND iv.index_version_id=v.index_version_id
   AND iv.state='current'
   AND NOT EXISTS(
    SELECT 1 FROM public.v5_index_version_resources r
     WHERE r.index_version_id=iv.index_version_id
       AND r.doc_id<>target.processing_doc_id
   );

 DELETE FROM public.v5_index_version_resources r
  USING public.v5_document_deletion_versions v
 WHERE v.job_id=job AND v.index_version_id=r.index_version_id
   AND v.stored_object_id=r.stored_object_id
   AND r.doc_id=target.processing_doc_id;

 DELETE FROM public.v5_dense_index_versions iv
  USING public.v5_document_deletion_versions v
 WHERE v.job_id=job AND iv.index_version_id=v.index_version_id
   AND NOT EXISTS(SELECT 1 FROM public.v5_index_version_resources r
                   WHERE r.index_version_id=iv.index_version_id)
   AND NOT EXISTS(SELECT 1 FROM public.v5_index_current_versions c
                   WHERE c.index_version_id=iv.index_version_id);

 DELETE FROM public.v5_index_versions WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_embeddings WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_chunks c USING public.v5_chunk_builds b
  WHERE c.build_id=b.build_id AND b.doc_id=target.processing_doc_id;
 DELETE FROM public.v5_chunk_builds WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_markdown_versions WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_captions WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id;

 UPDATE public.stored_objects o SET state='gone',rev=rev+1
  FROM public.v5_document_deletion_resources r
 WHERE r.job_id=job AND NOT r.shared AND r.state='verified'
   AND r.stored_object_id=o.object_id AND o.state<>'gone';
 DELETE FROM public.cleanups x
  USING public.v5_document_deletion_resources r
 WHERE r.job_id=job AND NOT r.shared AND x.object_id=r.stored_object_id;
 DELETE FROM public.stored_objects o
  WHERE o.object_id IN (
        SELECT stored_object_id FROM public.v5_document_deletion_resources
         WHERE job_id=job AND NOT shared)
    AND o.state='gone'
    AND NOT EXISTS(SELECT 1 FROM public.contents c WHERE c.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_artifacts a WHERE a.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_index_version_resources r WHERE r.stored_object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.pins p WHERE p.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.cleanups x WHERE x.object_id=o.object_id);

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

 DELETE FROM public.v5_document_processing_entries WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_kb_links WHERE document_id=target.document_id;
 DELETE FROM public.resource_grants WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.occurrences WHERE doc_id=target.processing_doc_id;
 DELETE FROM public.deletion_records WHERE doc_id=target.processing_doc_id;

 UPDATE public.v5_documents SET current_source_version_id=NULL WHERE document_id=target.document_id;
 DELETE FROM public.v5_document_source_versions WHERE document_id=target.document_id;
 DELETE FROM public.v5_documents WHERE document_id=target.document_id;
 DELETE FROM public.kb_documents WHERE kb_document_id=target.processing_doc_id;

 DELETE FROM public.contents c
  WHERE c.content_id=ANY(source_content_ids)
    AND NOT EXISTS(SELECT 1 FROM public.assets a WHERE a.content_id=c.content_id)
    AND NOT EXISTS(SELECT 1 FROM public.kb_documents d WHERE d.content_id=c.content_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_document_source_versions s WHERE s.content_id=c.content_id)
    AND NOT EXISTS(SELECT 1 FROM public.cleanups x WHERE x.object_id=c.object_id);

 DELETE FROM public.stored_objects o
  WHERE o.object_id IN (
        SELECT stored_object_id FROM public.v5_document_deletion_resources
         WHERE job_id=job AND NOT shared)
    AND o.state='gone'
    AND NOT EXISTS(SELECT 1 FROM public.contents c WHERE c.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_artifacts a WHERE a.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.v5_index_version_resources r WHERE r.stored_object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.pins p WHERE p.object_id=o.object_id)
    AND NOT EXISTS(SELECT 1 FROM public.cleanups x WHERE x.object_id=o.object_id);

 SELECT jsonb_object_agg(name,count) INTO before_counts FROM (VALUES
  ('documents',(SELECT count(*) FROM public.v5_documents WHERE document_id=target.document_id)),
  ('source_versions',(SELECT count(*) FROM public.v5_document_source_versions WHERE document_id=target.document_id)),
  ('processing_runs',(SELECT count(*) FROM public.v5_runs WHERE doc_id=target.processing_doc_id)),
  ('index_bindings',(SELECT count(*) FROM public.v5_index_version_resources WHERE doc_id=target.processing_doc_id)),
  ('kb_documents',(SELECT count(*) FROM public.kb_documents WHERE kb_document_id=target.processing_doc_id)),
  ('embeddings',(SELECT count(*) FROM public.v5_embeddings WHERE doc_id=target.processing_doc_id)),
  ('chunk_builds',(SELECT count(*) FROM public.v5_chunk_builds WHERE doc_id=target.processing_doc_id))
 ) q(name,count);
 IF EXISTS(SELECT 1 FROM jsonb_each_text(before_counts) e WHERE e.value<>'0') THEN
  RAISE EXCEPTION 'document metadata remains' USING ERRCODE='23514';
 END IF;
 UPDATE public.v5_document_deletions SET state='verified',finished_at=clock_timestamp(),
  updated_at=clock_timestamp(),last_error=NULL WHERE job_id=job;
 RETURN before_counts;
END;
$$;
"""


def _statements(script):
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
    raise RuntimeError("S7.8 deletion completion is forward-only.")

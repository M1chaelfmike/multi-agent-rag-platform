"""S7.8 closure. Clear display pointers before deleting document versions."""

from alembic import op


revision = "20261215_0033"
down_revision = "20261215_0032"
branch_labels = None
depends_on = None


DDL = r"""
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
     OR p.version_id IN (SELECT version_id FROM public.v5_versions WHERE doc_id=target.processing_doc_id)
     OR p.artifact_id IN (SELECT artifact_id FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id)
     OR p.index_id IN (SELECT index_id FROM public.v5_index_versions WHERE doc_id=target.processing_doc_id);
 DELETE FROM public.v5_artifact_inputs
  WHERE child_id IN (SELECT artifact_id FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id)
     OR parent_id IN (SELECT artifact_id FROM public.v5_artifacts WHERE doc_id=target.processing_doc_id);
 DELETE FROM public.v5_stage_artifacts WHERE doc_id=target.processing_doc_id;

 UPDATE public.kb_documents
    SET target_run_id=NULL,display_version_id=NULL,
        retrieval_version_id=NULL,candidate_version_id=NULL
  WHERE kb_document_id=target.processing_doc_id;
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
"""


def upgrade():
    op.execute(DDL)


def downgrade():
    raise RuntimeError(
        "document deletion pointer cleanup is retained; restore a reconciled backup."
    )

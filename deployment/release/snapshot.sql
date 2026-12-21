-- Run with psql -X -qAt -v ON_ERROR_STOP=1 -f snapshot.sql -o snapshot.json
-- Use an isolated, recovered V4 database. Keep the result as sensitive metadata.
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SET LOCAL statement_timeout = '90s';
SELECT json_build_object(
  'schema', (SELECT version_num FROM alembic_version),
  'libraries', COALESCE((SELECT json_agg(k ORDER BY k.id) FROM (
    SELECT id, name, description, status FROM knowledge_bases
  ) k), '[]'::json),
  'documents', COALESCE((SELECT json_agg(d ORDER BY d.id) FROM (
    SELECT doc.id, doc.source_file_id, src.sha256, src.size_bytes, src.storage_status,
           src.mime_type, src.bucket, src.object_key,
           (SELECT original_filename FROM batch_documents b WHERE b.document_id=doc.id
            ORDER BY b.created_at, b.id LIMIT 1) AS filename,
           ARRAY(SELECT kb_id FROM knowledge_base_documents l WHERE l.document_id=doc.id
                 ORDER BY kb_id) AS kb_ids
    FROM documents doc LEFT JOIN source_files src ON src.id=doc.source_file_id
  ) d), '[]'::json),
  'counts', json_build_object(
    'libraries', (SELECT count(*) FROM knowledge_bases),
    'files', (SELECT count(*) FROM source_files),
    'documents', (SELECT count(*) FROM documents),
    'links', (SELECT count(*) FROM knowledge_base_documents),
    'runs', (SELECT count(*) FROM processing_runs),
    'artifacts', (SELECT count(*) FROM document_artifacts),
    'bytes', (SELECT coalesce(sum(size_bytes),0) FROM source_files)
  )
);
COMMIT;

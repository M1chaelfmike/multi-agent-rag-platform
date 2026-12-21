-- Public-schema structural contract derived from actual Alembic revisions.
-- Exclude PostgreSQL-generated object IDs from the stored fingerprint.
SELECT jsonb_build_object(
    'relations', COALESCE((SELECT jsonb_agg(jsonb_build_array(c.relname,c.relkind) ORDER BY c.relname COLLATE "C")
        FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','S','f')), '[]'::jsonb),
    'columns', COALESCE((SELECT jsonb_agg(jsonb_build_array(c.relname,a.attname,
        format_type(a.atttypid,a.atttypmod),a.attnotnull,a.atthasdef) ORDER BY c.relname COLLATE "C",a.attnum)
        FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace JOIN pg_attribute a ON a.attrelid=c.oid
        WHERE n.nspname='public' AND c.relkind IN ('r','p','v','m','f') AND a.attnum>0 AND NOT a.attisdropped), '[]'::jsonb),
    'constraints', COALESCE((SELECT jsonb_agg(jsonb_build_array(c.relname,k.conname,k.contype,pg_get_constraintdef(k.oid),k.convalidated)
        ORDER BY c.relname COLLATE "C",k.conname COLLATE "C") FROM pg_constraint k JOIN pg_class c ON c.oid=k.conrelid
        JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='public'), '[]'::jsonb),
    'triggers', COALESCE((SELECT jsonb_agg(jsonb_build_array(c.relname,t.tgname,t.tgenabled) ORDER BY c.relname COLLATE "C",t.tgname COLLATE "C")
        FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname='public' AND NOT t.tgisinternal), '[]'::jsonb),
    'functions', COALESCE((SELECT jsonb_agg(p.proname ORDER BY p.proname COLLATE "C") FROM pg_proc p
        JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='public' AND NOT EXISTS
        (SELECT 1 FROM pg_depend d WHERE d.classid='pg_proc'::regclass AND d.objid=p.oid AND d.deptype='e')), '[]'::jsonb)
)
-- S7 adds index and write-guard definitions to the fingerprint. Preserve the
-- canonical representation of every earlier revision.
|| CASE WHEN to_regclass('public.v5_chunk_builds') IS NULL THEN '{}'::jsonb ELSE jsonb_build_object(
    's7_indexes', COALESCE((SELECT jsonb_agg(pg_get_indexdef(i.indexrelid) ORDER BY idx.relname COLLATE "C")
        FROM pg_index i JOIN pg_class idx ON idx.oid=i.indexrelid JOIN pg_class c ON c.oid=i.indrelid
        WHERE c.relnamespace='public'::regnamespace
          AND c.relname IN ('v5_chunk_builds','v5_chunks','v5_embeddings','v5_index_versions')), '[]'::jsonb),
    's7_row_security', COALESCE((SELECT jsonb_agg(jsonb_build_array(c.relname,c.relrowsecurity,c.relforcerowsecurity,
        p.polname,p.polcmd,p.polpermissive,ARRAY(SELECT (CASE WHEN role_id=0 THEN 'PUBLIC'
        ELSE pg_get_userbyid(role_id)::text END) COLLATE "C" FROM unnest(p.polroles) roles(role_id) ORDER BY 1),
        pg_get_expr(p.polqual,c.oid),pg_get_expr(p.polwithcheck,c.oid))
        ORDER BY c.relname COLLATE "C",p.polname COLLATE "C")
        FROM pg_class c LEFT JOIN pg_policy p ON p.polrelid=c.oid
        WHERE c.relnamespace='public'::regnamespace AND (c.relrowsecurity OR p.oid IS NOT NULL)), '[]'::jsonb),
    's7_trigger_definitions', COALESCE((SELECT jsonb_agg(pg_get_triggerdef(t.oid) ORDER BY c.relname COLLATE "C",
        t.tgname COLLATE "C") FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid
        WHERE c.relnamespace='public'::regnamespace AND t.tgname IN ('s72_artifact_kind','s72_document_pointers')), '[]'::jsonb),
    's7_function_definitions', COALESCE((SELECT jsonb_agg(pg_get_functiondef(p.oid) ORDER BY p.proname COLLATE "C")
        FROM pg_proc p WHERE p.pronamespace='public'::regnamespace
          AND p.proname IN ('s72_artifact_kind','s72_document_pointers')), '[]'::jsonb)
) END
-- 0044 keeps the serial guard for fixed workflows while allowing specialist branches.
|| CASE WHEN EXISTS (SELECT FROM pg_constraint WHERE conname='ck_workflow_role_execution'
    AND conrelid=to_regclass('public.v5_workflow_node_executions')) THEN jsonb_build_object(
    'workflow_indexes', (SELECT jsonb_agg(pg_get_indexdef(i.indexrelid) ORDER BY idx.relname COLLATE "C")
        FROM pg_index i JOIN pg_class idx ON idx.oid=i.indexrelid
        WHERE i.indrelid=to_regclass('public.v5_workflow_node_executions'))
) ELSE '{}'::jsonb END
|| CASE WHEN to_regclass('public.v5_document_ai_runs') IS NOT NULL THEN jsonb_build_object(
    'document_ai_indexes', (SELECT jsonb_agg(pg_get_indexdef(i.indexrelid) ORDER BY idx.relname COLLATE "C")
        FROM pg_index i JOIN pg_class idx ON idx.oid=i.indexrelid
        WHERE i.indrelid IN (to_regclass('public.v5_document_update_jobs'),to_regclass('public.v5_document_ai_runs')))
) ELSE '{}'::jsonb END

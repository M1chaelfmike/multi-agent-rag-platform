"""Closed PostgreSQL access contract for the isolated V5 development database."""
from sqlalchemy import text
from app.db import worker_acl_0038, worker_acl_0039, worker_acl_0040, worker_acl_0041, worker_acl_0042, worker_acl_0043, worker_acl_0044, worker_acl_0045

from app.db.bootstrap_store import BootstrapError, V5_APP, V5_DB, V5_MIGRATOR

# Destructive whole-dataset reset remains operator-only. The registry deletion
# transaction explicitly archives and removes registry_events (unlike config events).
TABLES = {
    "SELECT": "alembic_version",
    "SELECT, INSERT": """
        agent_node_model_profile_events system_default_model_events dynamic_config_events
        dynamic_config_keys model_registry_archive processing_run_model_configs
        processing_stage_runs batch_documents documents document_artifacts document_chunks
        chunk_builds upload_batches
    """,
    "SELECT, INSERT, DELETE": "model_registry_events knowledge_base_documents",
    "SELECT, INSERT, UPDATE": """
        agent_node_model_profiles system_default_models dynamic_configuration worker_config_status
        auto_index_requests knowledge_base_embedding_configs knowledge_base_embedding_rebuilds
        knowledge_base_reranker_bindings chunk_keyword_data processing_runs source_files
    """,
    "SELECT, INSERT, UPDATE, DELETE": """
        knowledge_bases model_registry model_identities dynamic_credentials vector_index_jobs
        vector_index_model_configs knowledge_base_vector_indexes
    """,
}
# SELECT FOR UPDATE requires UPDATE on at least one column, not on the whole row.
LOCK_ONLY = {"chunk_builds", "upload_batches"}
IDENTITY_RIGHTS = {
    "principals": {"SELECT", "INSERT", "UPDATE:status", "UPDATE:auth_epoch"},
    "local_credentials": {"SELECT", "INSERT", "UPDATE:password_hash"},
    "identity_sessions": {"SELECT", "INSERT", "DELETE", "UPDATE:revoked_at"},
    "identity_audit_events": {"INSERT"},
}
ASSET_RIGHTS = {
    "storage_generation": {"USAGE"},
    "stored_objects": {"SELECT", "INSERT", "UPDATE:state", "UPDATE:rev"},
    "contents": {"SELECT", "INSERT", "UPDATE:state", "UPDATE:rev"},
    "assets": {"SELECT", "INSERT", "UPDATE:state", "UPDATE:rev", "UPDATE:policy_epoch",
               "UPDATE:ephemeral", "UPDATE:expires_at"},
    "asset_upload_batches": {"SELECT", "INSERT"},
    "occurrences": {"SELECT", "INSERT"},
    "pins": {"SELECT", "INSERT", "UPDATE:released_at"},
    "cleanups": {"SELECT", "INSERT", "UPDATE:phase", "UPDATE:rev"},
    "deletion_records": {"INSERT"},
}
KNOWLEDGE_RIGHTS = {
    "v5_knowledge_bases": {"SELECT", "INSERT", "UPDATE:slug", "UPDATE:state", "UPDATE:policy_epoch",
                           "UPDATE:settings", "UPDATE:config_rev", "UPDATE:rev"},
    "kb_documents": {"SELECT", "INSERT", "UPDATE:name", "UPDATE:state", "UPDATE:policy_epoch",
                     "UPDATE:overrides", "UPDATE:rev"},
    "resource_grants": {"SELECT", "INSERT", "UPDATE:revoked_at", "UPDATE:rev"},
}
KNOWLEDGE_COMPLETION_RIGHTS = {
    "v5_knowledge_bases": {
        "UPDATE:name", "UPDATE:description", "UPDATE:visibility",
        "UPDATE:confidential", "UPDATE:updated_at",
    },
}
FUNCTIONS = {"cdp_lexemes(text)", "cdp_update_chunk_keywords()",
             "initialize_model_identity()", "reject_dynamic_config_event_change()"}
CHUNK_FOUNDATION_FUNCTIONS = {"s72_artifact_kind()", "s72_document_pointers()"}
INDEX_VERSION_RIGHTS = {
    "v5_index_publication_scopes": {
        "SELECT", "INSERT", "UPDATE:next_generation",
    },
    "v5_dense_index_versions": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:validated_at",
        "UPDATE:activated_at",
    },
    "v5_index_version_resources": {"SELECT", "INSERT"},
    "v5_index_current_versions": {
        "SELECT", "INSERT", "UPDATE:index_version_id", "UPDATE:generation",
        "UPDATE:rev", "UPDATE:switched_at",
    },
}
INDEX_VERSION_FUNCTIONS = {
    "s76_index_scope_guard()", "s76_index_version_guard()",
    "s76_binding_immutable()", "s76_current_pointer_check()",
}
USER_ADMIN_RIGHTS = {
    "user_accounts": {
        "SELECT", "INSERT", "UPDATE:name", "UPDATE:role", "UPDATE:status",
        "UPDATE:updated_at", "UPDATE:last_login_at",
    },
}
USER_ADMIN_FUNCTIONS = {"user_account_lifecycle_guard()"}
USER_ADMIN = "20261215_0026"
KNOWLEDGE_COMPLETION = "20261215_0027"
DOCUMENT_MANAGEMENT = "20261215_0028"
CONFIDENTIAL_VIEW = "20261215_0029"
TASK_CENTER = "20261217_0035"
DOCUMENT_RETRIEVAL = "20261217_0037"
CONFIDENTIAL_VIEW_RIGHTS = {
    "user_accounts": {"UPDATE:can_view_confidential"},
}
TASK_CENTER_RIGHTS = {
    "v5_document_update_jobs": {
        "UPDATE:run_number", "UPDATE:run_kind", "UPDATE:parent_job_id",
        "UPDATE:start_stage", "UPDATE:target_stage", "UPDATE:force_rebuild",
        "UPDATE:cancellation_requested_at", "UPDATE:cancellation_requested_by",
        "UPDATE:stage_summary",
    },
    "v5_document_run_stages": {
        "SELECT", "INSERT",
        "UPDATE:state", "UPDATE:attempt_count", "UPDATE:reused",
        "UPDATE:reused_from_job_id", "UPDATE:reused_from_run_number",
        "UPDATE:artifact_ids", "UPDATE:config_fingerprint",
        "UPDATE:error_code", "UPDATE:error_message",
        "UPDATE:started_at", "UPDATE:finished_at", "UPDATE:duration_ms",
        "UPDATE:detail", "UPDATE:updated_at",
    },
    "v5_document_run_attempts": {
        "SELECT", "INSERT",
        "UPDATE:state", "UPDATE:worker_id", "UPDATE:lease_token",
        "UPDATE:reused", "UPDATE:reused_from_job_id", "UPDATE:artifact_ids",
        "UPDATE:error_code", "UPDATE:error_message",
        "UPDATE:finished_at", "UPDATE:duration_ms", "UPDATE:detail",
    },
    "v5_document_processing_events": {"SELECT", "INSERT"},
}
DOCUMENT_RETRIEVAL_RIGHTS = {
    "v5_document_kb_links": {"UPDATE:retrieval_enabled"},
}
DOCUMENT_MANAGEMENT_RIGHTS = {
    "v5_documents": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:current_source_version_id",
        "UPDATE:name", "UPDATE:extension", "UPDATE:mime_type", "UPDATE:size_bytes",
        "UPDATE:sha256", "UPDATE:latest_source_revision", "UPDATE:updated_at", "UPDATE:rev",
        "UPDATE:confidential",
    },
    "v5_document_source_versions": {"SELECT", "INSERT", "UPDATE:state"},
    "v5_document_kb_links": {"SELECT", "INSERT", "UPDATE:state"},
    "v5_document_markdown_versions": {"SELECT", "INSERT"},
    "v5_document_processing_entries": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:updated_at", "UPDATE:details",
    },
    "v5_document_update_jobs": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:last_error",
        "UPDATE:started_at", "UPDATE:finished_at", "UPDATE:missing",
        "UPDATE:worker_id", "UPDATE:lease_token", "UPDATE:heartbeat_at",
        "UPDATE:lease_expires_at", "UPDATE:attempt_count",
    },
    "v5_document_deletions": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:last_error",
        "UPDATE:attempt", "UPDATE:plan", "UPDATE:updated_at", "UPDATE:finished_at",
    },
    "v5_document_deletion_resources": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:proof", "UPDATE:verified_at",
    },
    "v5_document_deletion_versions": {
        "SELECT", "INSERT", "UPDATE:state", "UPDATE:verified_at",
    },
    "v5_chunk_builds": {"SELECT"},
    "v5_chunks": {"SELECT"},
    "v5_embeddings": {"SELECT"},
    "v5_index_versions": {"SELECT"},
}
DOCUMENT_MANAGEMENT_FUNCTIONS = {
    "s78_document_scope(uuid,uuid)", "s78_binding_scope_guard()",
    "s78_purge_document(uuid)",
}


async def grant_initial(conn, *, before_archive=False):
    """Only after a verified empty-to-head migration. Never repair drift on reuse."""
    for privileges, names in TABLES.items():
        tables = ", ".join("public." + name for name in names.split()
                           if not (before_archive and name == "model_registry_archive"))
        await conn.execute(text(f"GRANT {privileges} ON {tables} TO {V5_APP}"))
    for name in LOCK_ONLY:
        await conn.execute(text(f"GRANT UPDATE (id) ON public.{name} TO {V5_APP}"))
    await conn.execute(text(f"GRANT EXECUTE ON FUNCTION public.cdp_lexemes(text) TO {V5_APP}"))


VALIDATION_DB = "cdp_v5_s6_check"


async def identity(conn, role, *, validation=False):
    row = (await conn.execute(text("""
        SELECT d.oid, host(inet_server_addr()), inet_server_port(), pg_postmaster_start_time()
        FROM pg_database d JOIN pg_namespace n ON n.nspname='public'
        WHERE d.datname=current_database() AND d.datname=:db
          AND current_user=:role AND session_user=current_user
          AND pg_get_userbyid(d.datdba)='cdp_v5_bootstrap'
          AND pg_get_userbyid(n.nspowner)='pg_database_owner'
          AND inet_server_addr() IS NOT NULL AND inet_server_port()=5432
          AND NOT pg_is_in_recovery() AND NOT current_setting('default_transaction_read_only')::boolean
          AND current_setting('server_version_num')::int >= 170000
          AND (SELECT count(*) FROM pg_roles r WHERE r.rolname IN ('cdp_v5_app','cdp_v5_migrator')
               AND r.rolcanlogin AND NOT (r.rolsuper OR r.rolcreaterole OR r.rolcreatedb
                   OR r.rolbypassrls OR r.rolreplication)
               AND NOT EXISTS (SELECT FROM pg_auth_members WHERE member=r.oid)
               AND NOT has_database_privilege(r.oid,d.oid,'CREATE,TEMP')
               AND has_schema_privilege(r.oid,n.oid,'USAGE')
               AND has_schema_privilege(r.oid,n.oid,'CREATE')=(r.rolname='cdp_v5_migrator')
               AND NOT EXISTS (SELECT FROM pg_namespace s WHERE s.oid<>n.oid
                     AND has_schema_privilege(r.oid,s.oid,'CREATE'))) = 2
          AND NOT EXISTS (SELECT FROM aclexplode(d.datacl) WHERE grantee=0 OR
               (grantee IN ('cdp_v5_app'::regrole,'cdp_v5_migrator'::regrole) AND is_grantable))
          AND NOT EXISTS (SELECT FROM aclexplode(n.nspacl) WHERE grantee=0 OR
               (grantee IN ('cdp_v5_app'::regrole,'cdp_v5_migrator'::regrole) AND is_grantable))
          AND EXISTS (SELECT FROM pg_default_acl WHERE defaclrole='cdp_v5_migrator'::regrole
                      AND defaclnamespace=0 AND defaclobjtype='f')
          AND NOT EXISTS (SELECT FROM pg_default_acl a, aclexplode(a.defaclacl) x
                          WHERE a.defaclrole='cdp_v5_migrator'::regrole AND x.grantee<>a.defaclrole)
    """), {"role": role, "db": VALIDATION_DB if validation else V5_DB})).one_or_none()
    if not row or role not in (V5_APP, V5_MIGRATOR):
        raise BootstrapError("DATABASE_TARGET_UNSAFE")
    return tuple(row)


def matches(rows, *, before_archive=False, identity_tables=False, asset_tables=False, knowledge_tables=False,
            authorization=False, processing=False, versions=False, index_versions=False,
            user_admin=False, knowledge_completion=False, document_management=False,
            confidential_view=False, task_center=False, document_retrieval=False):
    expected = {(name, privilege) for rights, names in TABLES.items()
                for name in names.split() for privilege in rights.split(", ")}
    expected.update((name, "UPDATE:id") for name in LOCK_ONLY)
    expected.add(("cdp_lexemes(text)", "EXECUTE"))
    if identity_tables:
        expected.update((table, right) for table, rights in IDENTITY_RIGHTS.items() for right in rights)
    if asset_tables:
        expected.update((table, right) for table, rights in ASSET_RIGHTS.items() for right in rights)
    if knowledge_tables:
        expected.update((table, right) for table, rights in KNOWLEDGE_RIGHTS.items() for right in rights)
    if authorization:
        expected.add(("kb_documents", "UPDATE:confidential"))
    if processing:
        for table, columns in {
            "kb_documents": "publish_generation target_run_id display_version_id",
            "v5_runs": "run_state cancellation_state publish_eligible completed_mask rev",
            "v5_stages": "state due attempt_count fencing_token current_attempt_id winner_id rev",
            "v5_attempts": "state heartbeat lease_expires_at progress error_code publication_digest",
            "v5_versions": "state", "v5_artifacts": "", "v5_stage_artifacts": "",
        }.items():
            expected.update((table, action) for action in ("SELECT", "INSERT"))
            expected.update((table, "UPDATE:" + col) for col in columns.split())
        expected.update((table, "SELECT") for table in ("v5_dependencies", "v5_artifact_inputs"))
    if versions:
        expected.update((table, action) for table in ("v5_captions", "v5_markdown_versions")
                        for action in ("SELECT", "INSERT"))
        expected.update({("v5_artifact_inputs", "INSERT"), ("kb_documents", "UPDATE:candidate_version_id")})
    if index_versions:
        expected.update((table, right) for table, rights in INDEX_VERSION_RIGHTS.items() for right in rights)
    if user_admin:
        expected.update((table, right) for table, rights in USER_ADMIN_RIGHTS.items() for right in rights)
    if knowledge_completion:
        expected.update(
            (table, right) for table, rights in KNOWLEDGE_COMPLETION_RIGHTS.items()
            for right in rights
        )
    if document_management:
        expected.update(
            (table, right) for table, rights in DOCUMENT_MANAGEMENT_RIGHTS.items()
            for right in rights
        )
        expected.add(("kb_documents", "UPDATE:content_id"))
        expected.add(("s78_purge_document(uuid)", "EXECUTE"))
    if confidential_view:
        expected.update(
            (table, right) for table, rights in CONFIDENTIAL_VIEW_RIGHTS.items()
            for right in rights
        )
    if task_center:
        expected.update(
            (table, right) for table, rights in TASK_CENTER_RIGHTS.items()
            for right in rights
        )
    if document_retrieval:
        expected.update(
            (table, right) for table, rights in DOCUMENT_RETRIEVAL_RIGHTS.items()
            for right in rights
        )
    if before_archive:
        expected.difference_update({("model_registry_archive", p) for p in ("SELECT", "INSERT")})
    return set(map(tuple, rows)) == expected


async def worker_safe(conn):
    return await conn.scalar(text("""
        SELECT EXISTS (
          SELECT 1 FROM pg_roles r JOIN pg_database d ON d.datname=current_database()
          JOIN pg_namespace n ON n.nspname='public'
          WHERE r.rolname='cdp_v5_worker' AND r.rolcanlogin
            AND NOT (r.rolsuper OR r.rolbypassrls OR r.rolcreatedb OR r.rolcreaterole
                     OR r.rolreplication OR r.rolinherit)
            AND NOT EXISTS (SELECT FROM pg_auth_members WHERE member=r.oid OR roleid=r.oid)
            AND NOT has_database_privilege(r.oid,d.oid,'CREATE,TEMP,CONNECT WITH GRANT OPTION')
            AND has_database_privilege(r.oid,d.oid,'CONNECT')
            AND has_schema_privilege(r.oid,n.oid,'USAGE')
            AND NOT has_schema_privilege(r.oid,n.oid,'USAGE WITH GRANT OPTION')
            AND NOT EXISTS (SELECT FROM pg_namespace s WHERE has_schema_privilege(r.oid,s.oid,'CREATE'))
            AND NOT EXISTS (SELECT FROM pg_class WHERE relowner=r.oid)
            AND NOT EXISTS (SELECT FROM pg_proc WHERE proowner=r.oid)
        )
    """))


async def permissions(conn, *, before_archive=False, identity_tables=True, asset_tables=True, knowledge_tables=True,
                      authorization=True, processing=True, versions=True, chunk_foundation=False,
                      index_versions=False, user_admin=False, knowledge_completion=False,
                      document_management=False, confidential_view=False, task_center=False,
                      document_retrieval=False):
    # With no membership, no ownership and no PUBLIC privileges the direct
    # ACL is the effective ACL. Reject unlisted columns, grantees and grant options.
    if asset_tables and not await conn.scalar(text("""
        SELECT EXISTS (SELECT FROM pg_sequence WHERE seqrelid=to_regclass('public.storage_generation')
            AND seqtypid='bigint'::regtype AND seqincrement=1 AND seqmin=1 AND NOT seqcycle)
    """)):
        return False
    rows = (await conn.execute(text("""
        WITH objects AS (
          SELECT oid,relname AS name,relowner AS owner,relacl AS acl,relkind AS kind
          FROM pg_class WHERE relnamespace='public'::regnamespace AND relkind IN ('r','p','S','v','m','f')
        ), funcs AS (
          SELECT oid::regprocedure::text AS name,proowner AS owner,prosecdef,proconfig,
                 coalesce(proacl,acldefault('f',proowner)) AS acl
          FROM pg_proc WHERE pronamespace='public'::regnamespace
        ), rights AS (
          SELECT name, owner, x.* FROM objects, aclexplode(acl) x
          UNION ALL SELECT name, owner, x.* FROM funcs, aclexplode(acl) x
          UNION ALL SELECT name, owner, grantor, grantee, privilege_type||':'||attname, is_grantable
             FROM objects o JOIN pg_attribute a ON a.attrelid=o.oid, aclexplode(attacl) x
        )
        SELECT name, CASE WHEN grantee=to_regrole('cdp_v5_worker') AND NOT is_grantable
                                  THEN 'WORKER:'||privilege_type
                             WHEN grantee='cdp_v5_app'::regrole AND NOT is_grantable
                             THEN privilege_type ELSE 'DENIED' END FROM rights WHERE grantee<>owner
        UNION ALL SELECT name,'OWNER' FROM objects WHERE owner<>'cdp_v5_migrator'::regrole
            OR kind <> CASE WHEN name='storage_generation' THEN 'S'::"char" ELSE 'r'::"char" END
        UNION ALL SELECT name,'UNSAFE' FROM funcs WHERE owner<>'cdp_v5_migrator'::regrole
          OR (prosecdef AND NOT (
            name='s78_purge_document(uuid)' AND EXISTS(
              SELECT 1 FROM unnest(coalesce(proconfig,'{}'::text[])) p
               WHERE replace(split_part(p,'=',2),' ','')='pg_catalog,public'
            )
          ))
        UNION ALL SELECT name,'FUNCTION' FROM funcs
    """))).all()
    revision = await conn.scalar(text("SELECT version_num FROM public.alembic_version"))
    manifests = {m.REVISION: m for m in (
        worker_acl_0038, worker_acl_0039, worker_acl_0040, worker_acl_0041, worker_acl_0042, worker_acl_0043, worker_acl_0044, worker_acl_0045,
    )}
    if revision == worker_acl_0045.REVISION:
        for table, expected in worker_acl_0045.APP.items():
            if {p for name, p in rows if name == table and not p.startswith("WORKER:")} != expected:
                return False
        rows = [(name, p) for name, p in rows if name not in worker_acl_0045.APP or p.startswith("WORKER:")]
    if revision in (worker_acl_0043.REVISION, worker_acl_0044.REVISION, worker_acl_0045.REVISION):
        for table, expected in worker_acl_0043.APP.items():
            if {p for name, p in rows if name == table} != expected:
                return False
        rows = [(name, p) for name, p in rows if name not in worker_acl_0043.APP]
    if revision in (worker_acl_0042.REVISION, worker_acl_0043.REVISION, worker_acl_0044.REVISION, worker_acl_0045.REVISION):
        for table in worker_acl_0042.TABLES:
            rights = {p for name, p in rows if name == table and not p.startswith("WORKER:")}
            if rights != {"SELECT"}:
                return False
        rows = [(name, p) for name, p in rows if name not in worker_acl_0042.TABLES or p.startswith("WORKER:")]
    if revision in (worker_acl_0040.REVISION, worker_acl_0041.REVISION, worker_acl_0042.REVISION, worker_acl_0043.REVISION, worker_acl_0044.REVISION, worker_acl_0045.REVISION):
        if {p for name, p in rows if name == "model_calls"} != {"SELECT", "INSERT", "WORKER:INSERT"}:
            return False
        rows = [(name, p) for name, p in rows if name != "model_calls" or p.startswith("WORKER:")]
    if revision in manifests:
        worker_acl = manifests[revision]
        if not await worker_safe(conn):
            return False
        actual = {(name, p[7:]) for name, p in rows if p.startswith("WORKER:")}
        if actual != set(worker_acl.grants()):
            return False
        rows = [(name, p) for name, p in rows if not p.startswith("WORKER:")]
        if ("worker_lock_only()", "FUNCTION") not in rows:
            return False
        rows.remove(("worker_lock_only()", "FUNCTION"))
    functions = FUNCTIONS | CHUNK_FOUNDATION_FUNCTIONS if chunk_foundation else FUNCTIONS
    if index_versions:
        functions |= INDEX_VERSION_FUNCTIONS
    if user_admin:
        functions |= USER_ADMIN_FUNCTIONS
    if document_management:
        functions |= DOCUMENT_MANAGEMENT_FUNCTIONS
    return ({name for name, p in rows if p == "FUNCTION"} == functions
            and matches(((name, p) for name, p in rows if p != "FUNCTION"),
                        before_archive=before_archive, identity_tables=identity_tables, asset_tables=asset_tables,
                        knowledge_tables=knowledge_tables, authorization=authorization, processing=processing,
                        versions=versions, index_versions=index_versions, user_admin=user_admin,
                        knowledge_completion=knowledge_completion,
                        document_management=document_management,
                        confidential_view=confidential_view,
                        task_center=task_center,
                        document_retrieval=document_retrieval))

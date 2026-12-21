"""Frozen 0038 grant manifest. Future changes require a new revision."""
WORKER = "cdp_v5_worker"
REVISION = "20261218_0038"

READ = """
alembic_version principals user_accounts v5_knowledge_bases kb_documents resource_grants
contents assets occurrences model_registry model_identities system_default_models
v5_documents v5_document_source_versions v5_document_kb_links
v5_document_processing_entries v5_document_update_jobs
v5_dependencies
""".split()
INSERT = """
v5_document_run_stages v5_markdown_versions v5_document_markdown_versions v5_document_run_attempts v5_runs v5_stages
v5_attempts stored_objects pins v5_artifacts v5_stage_artifacts v5_artifact_inputs
v5_versions v5_chunk_builds v5_chunks v5_embeddings v5_index_publication_scopes
v5_dense_index_versions v5_index_version_resources v5_index_current_versions
""".split()
UPDATE = {
    "v5_document_update_jobs": "state worker_id lease_token heartbeat_at lease_expires_at attempt_count started_at finished_at last_error stage_summary target_stage missing",
    "v5_document_processing_entries": "state updated_at details",
    "v5_document_run_stages": "state attempt_count reused reused_from_job_id reused_from_run_number artifact_ids config_fingerprint error_code error_message started_at finished_at duration_ms detail updated_at",
    "v5_document_run_attempts": "state reused reused_from_job_id artifact_ids error_code error_message finished_at duration_ms detail",
    "kb_documents": "display_version_id target_run_id publish_generation rev",
    "v5_runs": "run_state completed_mask rev publish_eligible cancellation_state",
    "v5_stages": "state current_attempt_id winner_id attempt_count fencing_token rev due",
    "v5_attempts": "state progress publication_digest heartbeat lease_expires_at error_code",
    "stored_objects": "state rev",
    "pins": "released_at",
    "v5_versions": "state",
    "v5_index_publication_scopes": "next_generation",
    "v5_dense_index_versions": "state validated_at activated_at",
    "v5_index_current_versions": "index_version_id generation rev switched_at",
}
# Row locks require UPDATE on one column. A statement trigger denies actual updates.
LOCK = {
    "principals": "principal_id", "v5_knowledge_bases": "kb_id", "assets": "asset_id",
    "v5_documents": "document_id", "v5_stage_artifacts": "artifact_id",
    "v5_artifacts": "artifact_id", "v5_embeddings": "embedding_id",
    "v5_chunk_builds": "build_id", "v5_chunks": "chunk_id",
    "v5_index_version_resources": "index_version_id",
}
RLS = """
v5_runs v5_stages v5_attempts v5_artifacts v5_stage_artifacts v5_artifact_inputs
v5_versions stored_objects pins v5_markdown_versions
""".split()


def grants():
    for table in READ + INSERT:
        yield table, "SELECT"
    for table in INSERT + ["v5_document_processing_events"]:
        yield table, "INSERT"
    for table, columns in {**UPDATE, **LOCK}.items():
        for column in columns.split():
            yield table, "UPDATE:" + column
    yield "storage_generation", "USAGE"

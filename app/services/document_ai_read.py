"""Read-side projections. Never change source names, builds or historical evidence."""
from sqlalchemy import text

from app.services.document_stages import DocumentStage, is_stage_open

# Only the current source is eligible. An active index outranks a newer
# unpublished build. Without an index, use the displayed verified Markdown.
MARKDOWN = """
    SELECT m.markdown_id, m.source_version_id, o.backend, o.object_key, o.checksum, o.size
      FROM v5_document_markdown_versions m
      JOIN v5_artifacts a ON a.artifact_id=m.markdown_id AND a.doc_id=d.processing_doc_id
                         AND a.state='verified'
      JOIN stored_objects o ON o.object_id=a.object_id AND o.generation=a.generation AND o.state='live'
      LEFT JOIN LATERAL (
          SELECT max(i.switched_at) AS active_at
            FROM v5_chunk_builds b JOIN v5_index_version_resources r ON r.build_id=b.build_id
            JOIN v5_index_current_versions i ON i.index_version_id=r.index_version_id
           WHERE b.markdown_id=m.markdown_id AND b.doc_id=d.processing_doc_id
             AND r.doc_id=b.doc_id
      ) publication ON true
     WHERE m.document_id=d.document_id AND m.source_version_id=d.current_source_version_id
       AND (publication.active_at IS NOT NULL OR EXISTS (
           SELECT FROM v5_versions v WHERE v.doc_id=d.processing_doc_id
             AND v.markdown_id=m.markdown_id AND v.state='published'
       ) OR (m.pipeline_run_id IS NULL OR EXISTS (
           SELECT FROM v5_runs p WHERE p.run_id=m.pipeline_run_id AND p.run_state='succeeded'
       )))
     ORDER BY publication.active_at DESC NULLS LAST, m.created_at DESC, m.markdown_id
     LIMIT 1
"""
TITLE_JOIN = f"""
    LEFT JOIN v5_document_ai_edits edits ON edits.document_id=d.document_id
    LEFT JOIN LATERAL (
        SELECT r.result->>'title' AS title FROM v5_document_ai_runs r
        JOIN v5_document_update_jobs j USING(job_id)
        JOIN LATERAL ({MARKDOWN}) current_md ON r.markdown_id=current_md.markdown_id
         WHERE r.document_id=d.document_id AND r.result IS NOT NULL
         ORDER BY j.run_number DESC LIMIT 1
    ) ai ON true
"""
TITLE = "coalesce(edits.fields->>'title', ai.title, d.name)"
SEARCH = """(d.name ILIKE :query OR edits.fields->>'title' ILIKE :query OR ai.title ILIKE :query
             OR EXISTS (SELECT FROM v5_document_source_versions sv
                         WHERE sv.source_version_id=d.current_source_version_id AND sv.filename ILIKE :query))"""
DENIES = """NOT EXISTS (
    SELECT FROM resource_grants g WHERE g.grantee_id=:actor AND g.doc_id=d.processing_doc_id
    AND g.action='view' AND g.effect='deny' AND g.revoked_at IS NULL
    AND (g.expiry IS NULL OR g.expiry>clock_timestamp()))"""
FIELDS = ("title", "description", "keywords")


async def can_process(api, document_id, *, super_admin):
    if super_admin:
        return True
    if api.actor.role != "ADMIN":
        return False
    return not await api.db.scalar(text("""
        SELECT EXISTS (SELECT FROM resource_grants g
         WHERE g.grantee_id=:actor AND g.action='process' AND g.effect='deny'
           AND g.revoked_at IS NULL AND (g.expiry IS NULL OR g.expiry>clock_timestamp())
           AND (g.doc_id=(SELECT processing_doc_id FROM v5_documents WHERE document_id=:doc)
                OR g.kb_id IN (SELECT kb_id FROM v5_document_kb_links
                                WHERE document_id=:doc AND state='active')))
    """), {"doc": document_id, "actor": api.owner})


async def projection(db, document_id):
    return (await db.execute(text(f"""
        SELECT md.*, d.name, d.state AS document_state, e.fields,
               coalesce(e.revision,0) + (SELECT count(*) FROM v5_document_ai_runs z
                 WHERE z.document_id=d.document_id AND z.result IS NOT NULL) AS revision,
               ok.result, ok.generated_at, ok.model, last_run.job_id,
               EXISTS(SELECT FROM v5_document_ai_runs r WHERE r.document_id=d.document_id
                       AND r.markdown_id=md.markdown_id AND r.sent>0) AS sent,
               last_run.state, last_run.last_error, last_run.markdown_id AS last_md,
               d.confidential OR EXISTS (
                   SELECT FROM v5_document_kb_links l JOIN v5_knowledge_bases k USING(kb_id)
                    WHERE l.document_id=d.document_id AND l.state='active' AND k.confidential
               ) AS restricted
          FROM v5_documents d
          LEFT JOIN LATERAL ({MARKDOWN}) md ON true
          LEFT JOIN v5_document_ai_edits e ON e.document_id=d.document_id
          LEFT JOIN LATERAL (
              SELECT r.result,r.generated_at,r.binding->>'model' AS model
                FROM v5_document_ai_runs r JOIN v5_document_update_jobs j USING(job_id)
               WHERE r.document_id=d.document_id AND r.markdown_id=md.markdown_id
                 AND r.result IS NOT NULL ORDER BY j.run_number DESC LIMIT 1
          ) ok ON true
          LEFT JOIN LATERAL (
              SELECT r.job_id,r.sent,r.markdown_id,j.state,j.last_error FROM v5_document_ai_runs r
              JOIN v5_document_update_jobs j USING(job_id)
              JOIN v5_document_source_versions sv ON sv.source_version_id=r.source_version_id
             WHERE r.document_id=d.document_id
             ORDER BY sv.revision DESC,j.run_number DESC LIMIT 1
          ) last_run ON true
         WHERE d.document_id=:doc
    """), {"doc": document_id})).mappings().one()


def info(row, *, manage):
    manual, generated = row["fields"] or {}, row["result"] or {}
    restricted = row["restricted"] or not is_stage_open(DocumentStage.MARKDOWN)
    status = "completed" if generated else "missing"
    if row["last_md"] and row["last_md"] != row["markdown_id"]:
        if not generated:
            status = "stale"
    elif row["state"] in ("queued", "running", "failed", "cancelled"):
        status = row["state"]
    if restricted:
        status = "restricted"
    return {
        **{key: manual.get(key, generated.get(key)) for key in FIELDS},
        "protected_fields": sorted(manual), "ai_fields": sorted(generated),
        "revision": row["revision"], "markdown_version_id": row["markdown_id"],
        "generated_at": row["generated_at"], "model": row["model"], "status": status,
        "job_id": row["job_id"] if manage else None,
        "error": row["last_error"] if manage and status == "failed" else None,
        "can_edit": manage, "can_generate": manage and not restricted and bool(row["markdown_id"])
            and len(manual) < len(FIELDS) and row["state"] not in ("queued", "running"),
    }


async def version_titles(db, items):
    """Decorate previously authorized results in one lookup, pinned to the cited version."""
    pairs = list({(item["document_id"], item["markdown_id"]) for item in items if item.get("markdown_id")})
    if not pairs:
        return {}
    rows = await db.execute(text("""
        SELECT q.doc,q.md,coalesce(e.fields->>'title',ai.title) AS title
          FROM unnest(CAST(:docs AS uuid[]), CAST(:mds AS uuid[])) AS q(doc,md)
          LEFT JOIN v5_document_ai_edits e ON e.document_id=q.doc AND e.markdown_id=q.md
          LEFT JOIN LATERAL (
              SELECT r.result->>'title' AS title FROM v5_document_ai_runs r JOIN v5_document_update_jobs j USING(job_id)
               WHERE r.document_id=q.doc AND r.markdown_id=q.md AND r.result IS NOT NULL
               ORDER BY j.run_number DESC LIMIT 1
          ) ai ON true
    """), {"docs": [d for d, _ in pairs], "mds": [m for _, m in pairs]})
    return {(r.doc, r.md): r.title for r in rows}

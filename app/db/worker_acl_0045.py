"""AI outputs are writable only by the Worker. Manual values stay API-owned."""
from app.db import worker_acl_0044 as previous

REVISION = "20261220_0045"
WORKER = previous.WORKER
APP = {
    "v5_document_ai_edits": {"SELECT", "INSERT", "UPDATE:fields", "UPDATE:revision",
                             "UPDATE:edited_by", "UPDATE:edited_at", "UPDATE:markdown_id"},
    "v5_document_ai_runs": {"SELECT", "INSERT"},
}


def grants():
    yield from previous.grants()
    for table in ("v5_document_processing_entries", "v5_document_update_jobs"):
        yield table, "INSERT"  # RLS limits inserts to independent document_ai jobs
    yield "v5_document_ai_edits", "SELECT"
    for right in ("SELECT", "INSERT", "UPDATE:sent", "UPDATE:result", "UPDATE:generated_at"):
        yield "v5_document_ai_runs", right

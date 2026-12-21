"""The binding trigger invokes this predicate as the Worker."""
from app.db import worker_acl_0040 as previous

WORKER = previous.WORKER
REVISION = "20261218_0041"


def grants():
    yield from previous.grants()
    yield "s78_document_scope(uuid,uuid)", "EXECUTE"

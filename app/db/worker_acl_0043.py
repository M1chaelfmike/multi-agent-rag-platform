"""0043 retains every previous worker grant and gives workflow access only to the API."""
from app.db.worker_acl_0042 import WORKER, grants

REVISION = "20261219_0043"


def _rights(*updates, delete=True):
    rights = {"SELECT", "INSERT"} | {"UPDATE:" + column for column in updates}
    return rights | ({"DELETE"} if delete else set())


APP = {
    "v5_workflow_schemes": _rights("name", "description", "config", "row_version", "updated_by",
                                    "updated_at", "deleted_at", delete=False),
    "v5_workflow_runs": _rights("status", "source", "result", "error_code", "last_seq", "pruned_through",
                                 "started_at", "finished_at", "cancel_requested_at", "lease_until",
                                 "snapshot", "question", "usage_summary"),
    "v5_workflow_node_executions": _rights("status", "output_data", "reason", "finished_at"),
    "v5_workflow_events": _rights(),
    "v5_workflow_evidence": _rights(),
}

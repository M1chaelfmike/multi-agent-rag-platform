"""0044 changes only execution constraints. No new privileges."""
from app.db.worker_acl_0043 import APP, WORKER, grants

REVISION = "20261220_0044"

__all__ = ["REVISION", "APP", "WORKER", "grants"]

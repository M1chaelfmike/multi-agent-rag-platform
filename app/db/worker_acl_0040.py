"""Worker can append attempts but cannot inspect global usage."""
from app.db import worker_acl_0039 as previous

WORKER = previous.WORKER
REVISION = "20261218_0040"


def grants():
    yield from previous.grants()
    yield "model_calls", "INSERT"

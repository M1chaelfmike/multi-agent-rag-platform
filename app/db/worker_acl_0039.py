"""Read-only evidence required by versions.live when validating chunk inputs."""
from app.db import worker_acl_0038 as previous

WORKER = previous.WORKER
REVISION = "20261218_0039"
EVIDENCE = {
    "v5_captions": ("artifact_id", "image_id", "prompt_digest"),
    "cleanups": ("object_id", "phase"),
}


def grants():
    yield from previous.grants()
    for table, columns in EVIDENCE.items():
        for column in columns:
            yield table, "SELECT:" + column

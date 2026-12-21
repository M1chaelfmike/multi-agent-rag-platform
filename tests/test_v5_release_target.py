"""Production bootstrap is a process-level choice and cannot fall back to a dev DB."""
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("environment", ["development", "production", "typo"])
def test_release_target_is_closed(environment):
    code = """
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from app.db.bootstrap_store import BootstrapError, BootstrapStore, Target, V5_APP, V5_DB, V5_MIGRATOR
from deployment.v5.guard import HOST

prod = os.environ["CDP_DEPLOYMENT_TARGET"] == "production"
assert V5_DB == ("cdp_v5_prod" if prod else "cdp_v5_dev")
assert HOST == ("cdp-v5-prod-postgres-1" if prod else "cdp-v5-dev-postgres-1")
with TemporaryDirectory() as tmp:
    assert BootstrapStore(Path(tmp)).managed is prod
for role in (V5_APP, V5_MIGRATOR):
    for host, port, db, user, expected in [
        (HOST, 5432, V5_DB, role, True),
        (HOST, 5432, V5_DB, "cdp_v5_worker", False),
        ("127.0.0.1", 25432, "cdp_v5_dev", role, not prod),
        ("cdp-v5-dev-postgres-1", 5432, "cdp_v5_dev", role, not prod),
        ("cdp-v5-prod-postgres-1", 5432, "cdp_v5_prod", role, prod),
        ("cdp-v5-dev-postgres-1", 5432, "cdp_v5_prod", role, False),
        ("cdp-v5-prod-postgres-1", 5432, "cdp_v5_dev", role, False),
        ("legacy", 5432, "document_rag", "cdp_app", False),
    ]:
        candidate = Target(host=host, port=port, database=db, username=user)
        if prod:
            assert candidate.v5
        try:
            candidate.require_role(role)
        except BootstrapError as error:
            assert not expected and str(error) == "DATABASE_TARGET_UNSAFE"
        else:
            assert expected
"""
    env = dict(os.environ, CDP_DEPLOYMENT_TARGET=environment)
    env.pop("CDP_DATABASE_BOOTSTRAP", None)
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if environment == "typo":
        assert proc.returncode != 0 and "INVALID_DEPLOYMENT_TARGET" in proc.stderr
    else:
        assert proc.returncode == 0, proc.stderr

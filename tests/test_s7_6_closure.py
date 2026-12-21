"""S7.6 engineering closure: schema contract, migration step, and real ACL shape."""
import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.db import bootstrap_postgres as pg
from app.db import bootstrap_v5
from scripts import validate_v5_upgrade


def test_s76_schema_fingerprint_and_forward_step_are_registered():
    head, fingerprints = pg.schema_contract()
    assert head == "20261220_0045"
    assert fingerprints[head] != fingerprints["20261220_0044"]
    assert fingerprints[head] != fingerprints["20261219_0043"]
    assert fingerprints[head] != fingerprints["20261219_0042"]
    assert fingerprints[head] != fingerprints["20261218_0041"]
    assert fingerprints["20261218_0041"] == fingerprints["20261218_0040"]
    assert fingerprints[head] != fingerprints["20261218_0039"]
    assert fingerprints["20261218_0039"] == fingerprints["20261218_0038"]
    assert fingerprints["20261217_0035"] == (
        "179c37acab99d29e39e503a51718a0f60549abe4e3b1642ba30e90b09737b9b4"
    )
    assert fingerprints["20261215_0025"] == (
        "43cf74af03d728fc5b1590ba8f605fd317137cffd22c53f4773d43f311dac5fe"
    )
    assert validate_v5_upgrade.STEPS["20261214_0024"] == "20261215_0025"
    assert validate_v5_upgrade.STEPS["20261215_0027"] == "20261215_0028"
    assert validate_v5_upgrade.STEPS["20261215_0029"] == "20261215_0030"
    assert validate_v5_upgrade.STEPS["20261215_0030"] == "20261215_0031"
    assert validate_v5_upgrade.STEPS["20261215_0031"] == "20261215_0032"
    assert validate_v5_upgrade.STEPS["20261215_0032"] == "20261215_0033"
    assert validate_v5_upgrade.STEPS["20261215_0033"] == "20261216_0034"
    assert validate_v5_upgrade.STEPS["20261216_0034"] == "20261217_0035"
    assert validate_v5_upgrade.STEPS["20261217_0037"] == "20261218_0038"
    assert validate_v5_upgrade.STEPS["20261218_0038"] == "20261218_0039"
    assert validate_v5_upgrade.STEPS["20261218_0039"] == "20261218_0040"
    assert validate_v5_upgrade.STEPS["20261218_0040"] == "20261218_0041"
    assert validate_v5_upgrade.STEPS["20261218_0041"] == "20261219_0042"
    assert validate_v5_upgrade.STEPS["20261219_0042"] == "20261219_0043"
    assert validate_v5_upgrade.STEPS["20261219_0043"] == "20261220_0044"
    assert validate_v5_upgrade.STEPS["20261220_0044"] == head
    from app.db import worker_acl_0038, worker_acl_0039, worker_acl_0040, worker_acl_0041
    assert worker_acl_0040.REVISION == "20261218_0040"
    assert worker_acl_0041.REVISION == "20261218_0041"
    from app.db import worker_acl_0042
    from app.db import worker_acl_0043
    assert worker_acl_0042.REVISION == "20261219_0042"
    from app.db import worker_acl_0044
    assert worker_acl_0043.REVISION == "20261219_0043"
    from app.db import worker_acl_0045
    assert worker_acl_0044.REVISION == "20261220_0044"
    assert worker_acl_0045.REVISION == head
    assert set(worker_acl_0045.grants()) == set(worker_acl_0044.grants()) | {
        ("v5_document_update_jobs", "INSERT"), ("v5_document_processing_entries", "INSERT"),
        ("v5_document_ai_edits", "SELECT"),
        *(("v5_document_ai_runs", p) for p in ("SELECT", "INSERT", "UPDATE:sent", "UPDATE:result", "UPDATE:generated_at")),
    }
    assert set(worker_acl_0044.grants()) == set(worker_acl_0043.grants())
    assert worker_acl_0044.APP == worker_acl_0043.APP
    assert set(worker_acl_0043.grants()) == set(worker_acl_0042.grants())
    assert set(worker_acl_0042.grants()) == set(worker_acl_0041.grants()) | {
        ("v5_lexical_projections", "SELECT"), ("v5_lexical_projections", "INSERT"),
        ("v5_lexical_projections", "UPDATE:published"), ("v5_lexical_terms", "SELECT"),
        ("v5_lexical_terms", "INSERT"), ("cdp_lexemes(text)", "EXECUTE"),
    }
    assert set(worker_acl_0041.grants()) == set(worker_acl_0040.grants()) | {
        ("s78_document_scope(uuid,uuid)", "EXECUTE")
    }
    assert set(worker_acl_0040.grants()) == set(worker_acl_0039.grants()) | {("model_calls", "INSERT")}
    previous = set(worker_acl_0038.grants())
    assert set(worker_acl_0039.grants()) == previous | {
        ("cleanups", "SELECT:object_id"), ("cleanups", "SELECT:phase"),
        ("v5_captions", "SELECT:artifact_id"), ("v5_captions", "SELECT:image_id"),
        ("v5_captions", "SELECT:prompt_digest"),
    }


@pytest.mark.asyncio
async def test_s76_isolated_pg17_has_exact_application_acl_shape():
    raw = os.environ.get("DATABASE_URL", "")
    if "/cdp_v5_s76_" not in raw:
        pytest.skip("requires the disposable S7.6 PG17 database")
    engine = create_async_engine(raw)
    try:
        async with engine.connect() as connection:
            head, _ = pg.schema_contract()
            assert await connection.scalar(text("SELECT version_num FROM alembic_version")) == head
            assert await bootstrap_v5.permissions(
                connection,
                chunk_foundation=True,
                index_versions=True,
                user_admin=True,
                knowledge_completion=True,
                document_management=True,
                confidential_view=True,
                task_center=True,
                document_retrieval=True,
            )
    finally:
        await engine.dispose()

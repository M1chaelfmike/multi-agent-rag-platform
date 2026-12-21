"""S7.5-CV independent registration checks. No DDL, grants or pointer writes."""

from contextlib import asynccontextmanager

import asyncpg
import pytest

FUNCTIONAL = "BLOCKED: trusted receipt and Dense StoredObject registration contract not frozen"
AUTHORIZATION = "BLOCKED: no registration boundary or isolated App Runtime login binding"


async def _read_object(connection, object_id):
    """Use a separate asyncpg observer after commit, scoped to a run-owned ID."""
    row = await connection.fetchrow(
        """SELECT object_id, generation, backend, object_key, object_version,
                  checksum, size, state, attempt_id
             FROM stored_objects WHERE object_id = $1""",
        object_id,
    )
    assert row is not None and row["backend"] == "milvus"
    return dict(row)


async def _check_runtime(connection, app_role, migrator_role):
    """Require a direct app login. A migrator using SET ROLE cannot qualify."""
    identity = await connection.fetchrow(
        """SELECT session_user AS login, current_user AS effective,
                  rolsuper, rolbypassrls, rolcreaterole,
                  pg_has_role(current_user, $1::name, 'MEMBER') AS migrator_member
             FROM pg_roles WHERE rolname = current_user""",
        migrator_role,
    )
    assert identity["login"] == identity["effective"] == app_role
    assert app_role != migrator_role
    assert not any(identity[key] for key in (
        "rolsuper", "rolbypassrls", "rolcreaterole", "migrator_member",
    ))


@asynccontextmanager
async def _expect_sql_denial(connection):
    """Run a single direct ACL probe in a transaction that cannot commit."""
    transaction = connection.transaction()
    await transaction.start()
    try:
        with pytest.raises(asyncpg.InsufficientPrivilegeError) as denied:
            yield
        assert denied.value.sqlstate == "42501"
    finally:
        await transaction.rollback()


@pytest.fixture(scope="module")
def registrations():
    # Bind to two real, independently verified seals after contract freeze.
    # Observe first commit, replay, and second generation via _read_object.
    # Return observer snapshots only, never a service success flag.
    pytest.skip(FUNCTIONAL)


def test_functional_idempotence(registrations):
    first, replay, _ = registrations
    assert first == replay


def test_functional_generation_isolation(registrations):
    first, _, second = registrations
    assert first["object_id"] != second["object_id"]
    assert first["generation"] != second["generation"]


@pytest.mark.parametrize("case", [
    "valid-seal-and-document-build-embedding-lineage",
    "unsealed-resource", "invalid-signature", "wrong-collection",
    "stale-attempt", "old-generation-replay", "no-ready-winner-retrieval",
])
def test_functional_registration(case):
    # Rejections require unchanged independent PG snapshots. Replaying an
    # obsolete generation is distinct from retrying the current registration.
    pytest.skip(FUNCTIONAL)


@pytest.fixture(scope="module")
def runtime():
    # Bind a fresh direct login to the isolated PG17 database and run
    # _check_runtime. Do not depend on the privileged functional fixture.
    pytest.skip(AUTHORIZATION)


@pytest.mark.parametrize("case", [
    "forge-seal", "bypass-registration", "direct-insert", "direct-update",
])
def test_authorization_runtime(runtime, case):
    # For direct SQL, use otherwise valid input and require server SQLSTATE
    # 42501 plus unchanged observer state. Constraint failures are not ACLs.
    pytest.skip(AUTHORIZATION)

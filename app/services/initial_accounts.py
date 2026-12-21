"""One-time local production bootstrap. Supply a single password line on stdin."""
import asyncio
import sys

from pydantic import SecretStr
from sqlalchemy import text

from app.db import bootstrap_runtime, bootstrap_v5
from app.db.bootstrap_store import V5_APP, V5_PRODUCTION
from app.models.identity import Principal
from app.repositories.identity import INITIAL_SCRYPT_V1, SCRYPT_V1, IdentityRepository
from app.services.authentication import ISSUER, password_verifier, validate_password


ACCOUNTS = (
    ("SUPERADMIN", "超级管理员", "SUPER_ADMIN"),
    ("ADMIN01", "管理员", "ADMIN"),
    ("USER01", "普通用户", "USER"),
)


class InitializationError(RuntimeError):
    pass


def read_password(stream):
    if stream.isatty():
        raise InitializationError("PROTECTED_STDIN_REQUIRED")
    raw = stream.read(1027).removesuffix(b"\n").removesuffix(b"\r")
    if len(raw) > 1024 or b"\n" in raw or b"\r" in raw:
        raise InitializationError("ONE_LINE_REQUIRED")
    password = SecretStr(raw.decode("utf-8"))
    validate_password(password)
    return password


async def rotation_pending(db):
    rows = (await db.execute(text("""
        SELECT p.subject, a.role, a.name, get_byte(c.password_hash,0) AS marker
        FROM principals p
        JOIN user_accounts a ON a.user_id=p.principal_id
        JOIN local_credentials c ON c.user_id=p.principal_id
        WHERE p.issuer='local' AND p.kind='user' AND p.status='active' AND a.status='ACTIVE'
    """))).all()
    if ({(row.subject, row.name, row.role) for row in rows} != set(ACCOUNTS)
            or await db.scalar(text("SELECT count(*) FROM principals WHERE kind='user'")) != len(ACCOUNTS)
            or any(row.marker not in (INITIAL_SCRYPT_V1, SCRYPT_V1) for row in rows)):
        raise InitializationError("INITIAL_ACCOUNT_SET_MISMATCH")
    return any(row.marker == INITIAL_SCRYPT_V1 for row in rows)


async def initialize(db, password: SecretStr):
    """Use the same SA lock, service audit actor and local scrypt credentials as user administration."""
    if not db.in_transaction():
        raise InitializationError("TRANSACTION_REQUIRED")
    await db.execute(text("SELECT pg_advisory_xact_lock(1129531982, 1)"))
    if await db.scalar(text("""
        SELECT EXISTS(SELECT FROM principals WHERE kind='user') OR EXISTS(SELECT FROM user_accounts)
            OR EXISTS(SELECT FROM local_credentials) OR EXISTS(SELECT FROM identity_sessions)
    """)):
        raise InitializationError("FRESH_DATABASE_REQUIRED")
    repo = IdentityRepository(db)
    await repo.provision("internal", "identity-operator", "service")
    operator = await repo.lock(
        Principal.issuer == "internal", Principal.subject == "identity-operator",
        Principal.kind == "service", Principal.status == "active",
    )
    if operator is None:
        raise InitializationError("OPERATOR_UNAVAILABLE")
    for subject, name, role in ACCOUNTS:
        user_id = await repo.provision_user(ISSUER, subject, name, role)
        if user_id is None:
            raise InitializationError("INITIAL_ACCOUNT_CONFLICT")
        await repo.set_verifier(user_id, await password_verifier(password, initial=True))
        action = "user.super_admin_initialize" if role == "SUPER_ADMIN" else "user.create"
        await repo.audit(operator.principal_id, action, "allow", user_id)
    if not await rotation_pending(db):
        raise InitializationError("ROTATION_FLAG_MISSING")


async def run(command, stream):
    if command not in {"initialize", "status", "require-rotated"}:
        raise InitializationError("INVALID_OPERATION")
    if not V5_PRODUCTION or not bootstrap_runtime.bootstrap_store().managed:
        raise InitializationError("MANAGED_PRODUCTION_REQUIRED")
    password = read_password(stream) if command == "initialize" else None
    manager = bootstrap_runtime.managed_manager()
    try:
        async with manager.session_factory.begin() as db:
            await bootstrap_v5.identity(db, V5_APP)
            if await db.scalar(text("SELECT version_num FROM alembic_version")) != bootstrap_runtime.postgres.schema_contract()[0]:
                raise InitializationError("SCHEMA_NOT_CURRENT")
            if password is not None:
                await initialize(db, password)
            pending = await rotation_pending(db)
    finally:
        await manager.dispose()
    if pending and command == "require-rotated":
        raise InitializationError("PASSWORD_CHANGE_REQUIRED")
    for subject, _, role in ACCOUNTS:
        print(subject, role)
    print("PASSWORD_CHANGE_REQUIRED" if pending else "ROTATION_COMPLETE")


def main():
    try:
        if len(sys.argv) != 2:
            raise InitializationError("EXPECTED_ONE_OPERATION")
        asyncio.run(run(sys.argv[1], sys.stdin.buffer))
    except InitializationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        # Input, connection and SQL errors may carry private values. Never echo them.
        print("INITIAL_ACCOUNT_OPERATION_FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

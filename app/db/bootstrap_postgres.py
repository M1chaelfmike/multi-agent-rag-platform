"""Pinned connection policy and transactional first-run schema checks."""

import asyncio
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from ipaddress import ip_address, ip_network
import json
import os
from pathlib import Path
import re
import socket
import ssl

import asyncpg
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.db.bootstrap_store import BootstrapError, Target
from app.db import bootstrap_v5


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_SQL = Path(__file__).with_name("bootstrap_schema.sql").read_text(encoding="utf8")
DDL_LOCK = 4209411101


@lru_cache(maxsize=1)
def schema_contract():
    scripts = ScriptDirectory(str(ROOT / "alembic"))
    head = scripts.get_current_head()
    fingerprints = json.loads(Path(__file__).with_name("bootstrap_schema.json").read_text(encoding="utf8"))
    if not head or set(fingerprints) != {item.revision for item in scripts.walk_revisions()}:
        raise RuntimeError("Bootstrap schema contract does not match Alembic")
    return head, fingerprints


async def pinned_host(target: Target) -> str:
    # This deployment-operated allowlist is independent of Cloud Provider SSRF policy.
    allowed = {part.strip().lower() for part in os.getenv("CDP_SETUP_DATABASE_TARGETS", "").split(",") if part.strip()}
    host = f"[{target.host}]" if ":" in target.host else target.host
    if f"{host}:{target.port}" not in allowed:
        raise BootstrapError("DATABASE_TARGET_DENIED")
    try:
        networks = tuple(ip_network(value.strip()) for value in os.getenv("CDP_SETUP_DATABASE_NETWORKS", "").split(",")
                         if value.strip())
    except ValueError:
        raise BootstrapError("DATABASE_TARGET_DENIED") from None
    async with asyncio.timeout(4):
        results = await asyncio.get_running_loop().getaddrinfo(target.host, target.port, type=socket.SOCK_STREAM)
    addresses = []
    for item in results:
        ip = ip_address(item[4][0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if (ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved or ip in ip_network("198.18.0.0/15")
                or not (ip.is_global or any(ip in network for network in networks))):
            raise BootstrapError("DATABASE_TARGET_DENIED")
        addresses.append(ip)
    if not addresses:
        raise BootstrapError("DATABASE_TARGET_DENIED")
    return str(addresses[0])


class _PinnedTLS(ssl.SSLContext):
    def __new__(cls, name: str):
        context = super().__new__(cls, ssl.PROTOCOL_TLS_CLIENT)
        context.name = name
        context.load_default_certs()
        return context

    def wrap_bio(self, incoming, outgoing, server_side=False, server_hostname=None, session=None):
        # PostgreSQL receives the validated numeric address. Verify the certificate against the configured DNS name.
        return super().wrap_bio(incoming, outgoing, server_side=server_side, server_hostname=self.name, session=session)


async def connect(target: Target, password: SecretStr, *, command_timeout: int = 90):
    host = await pinned_host(target)
    tls: ssl.SSLContext | str = target.ssl_mode
    if target.ssl_mode == "verify-full":
        tls = _PinnedTLS(target.host)
    elif target.ssl_mode == "verify-ca":
        tls = ssl.create_default_context()
        tls.check_hostname = False
    return await asyncpg.connect(host=host, port=target.port, database=target.database, user=target.username,
                                 password=password.get_secret_value(), ssl=tls, timeout=4,
                                 command_timeout=command_timeout,
                                 server_settings={"search_path": "public"})


@dataclass(frozen=True)
class Inspection:
    state: str
    code: str | None = None
    revision: str | None = None
    action: str | None = None
    server_version: int | None = None
    identity: str | None = None

    def public(self):
        return {"state": self.state, "code": self.code, "revision": self.revision, "action": self.action,
                "target_revision": schema_contract()[0], "server_version": self.server_version}


async def inspect_connection(conn, *, migration=False, validation=False) -> Inspection:
    head, fingerprints = schema_contract()
    facts = (await conn.execute(text("""
        SELECT current_setting('server_version_num')::int AS version, pg_is_in_recovery() AS standby,
               current_setting('default_transaction_read_only')::boolean AS default_read_only,
               r.rolsuper AS is_superuser,
               current_database() || ':' || d.oid || ':' || r.oid || ':' || COALESCE(host(inet_server_addr()), '') AS identity,
               to_regnamespace('public') IS NOT NULL AS has_schema,
               has_schema_privilege(r.oid, to_regnamespace('public'), 'USAGE') AS schema_use,
               has_schema_privilege(r.oid, to_regnamespace('public'), 'CREATE') AS schema_create
        FROM pg_database d, pg_roles r WHERE d.datname=current_database() AND r.rolname=current_user
    """))).mappings().one()
    version, identity = facts["version"], facts["identity"]

    def result(state, code=None, revision=None, action=None):
        return Inspection(state, code, revision, action, version, identity)

    if version < 170000:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_VERSION_UNSUPPORTED")
    if facts["standby"] or facts["default_read_only"] or facts["is_superuser"] or identity.split(":", 1)[0] in {"postgres", "template0", "template1"}:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_TARGET_UNSAFE")
    if not facts["has_schema"] or not facts["schema_use"]:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_SCHEMA_PERMISSION_REQUIRED")
    database = identity.split(":", 1)[0]
    if (database in {"cdp_v5_s12_check", "cdp_v5_s2_check", "cdp_v5_s3_check", "cdp_v5_s4_check", "cdp_v5_restore_check"}
            or validation != (database == bootstrap_v5.VALIDATION_DB)):
        return result("DATABASE_INCOMPATIBLE", "DATABASE_TARGET_UNSAFE")
    v5 = validation or database == bootstrap_v5.V5_DB
    if v5:
        try:
            await bootstrap_v5.identity(conn, bootstrap_v5.V5_MIGRATOR if migration else bootstrap_v5.V5_APP,
                                        validation=validation)
        except BootstrapError as error:
            return result("DATABASE_INCOMPATIBLE", str(error))
    structure = (await conn.execute(text(SCHEMA_SQL))).scalar_one()
    catalog = json.loads(structure) if isinstance(structure, str) else structure
    if not any(catalog.values()):
        if not facts["schema_create"]:
            return result("DATABASE_INCOMPATIBLE", "DATABASE_MIGRATION_PERMISSION_REQUIRED")
        return result("DATABASE_EMPTY", action="initialize")
    kinds = dict(catalog["relations"])
    if kinds.get("alembic_version") != "r":
        return result("DATABASE_INCOMPATIBLE", "DATABASE_UNKNOWN_SCHEMA")
    columns = [row for row in catalog["columns"] if row[0] == "alembic_version"]
    if columns != [["alembic_version", "version_num", "character varying(32)", True, False]]:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_SCHEMA_MISMATCH")
    if not (await conn.execute(text("SELECT has_table_privilege('public.alembic_version', 'SELECT')"))).scalar_one():
        return result("DATABASE_INCOMPATIBLE", "DATABASE_RUNTIME_PERMISSION_REQUIRED")
    versions = (await conn.execute(text("SELECT version_num FROM public.alembic_version LIMIT 2"))).scalars().all()
    revision = versions[0] if len(versions) == 1 and re.fullmatch(r"\d{8}_\d{4}", versions[0]) else None
    if revision is None:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_SCHEMA_MISMATCH")
    if revision not in fingerprints:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_NEWER_REVISION" if revision > head else "DATABASE_UNKNOWN_REVISION", revision)
    # Canonical PostgreSQL jsonb text is independent of asyncpg codec choice.
    signature = (await conn.execute(text(f"SELECT ({SCHEMA_SQL})::text"))).scalar_one()
    if sha256(signature.encode()).hexdigest() != fingerprints[revision]:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_SCHEMA_MISMATCH", revision)
    if v5:
        if revision != head:
            if not validation and (revision != "20261214_0022" or not await bootstrap_v5.permissions(
                    conn, versions=False)):
                return result("DATABASE_INCOMPATIBLE", "DATABASE_RUNTIME_PERMISSION_REQUIRED", revision)
            if not migration or not facts["schema_create"] or not (await conn.execute(text("""
                SELECT bool_and(relowner=current_user::regrole) FROM pg_class
                WHERE relnamespace='public'::regnamespace AND relkind IN ('r','p','S')
            """))).scalar_one():
                return result("DATABASE_INCOMPATIBLE", "DATABASE_MIGRATION_PERMISSION_REQUIRED", revision)
            return result("MIGRATION_REQUIRED", revision=revision, action="migrate")
        if not await bootstrap_v5.permissions(
                conn, chunk_foundation=revision >= "20261214_0024",
                index_versions=revision >= "20261215_0025",
                user_admin=revision >= bootstrap_v5.USER_ADMIN,
                knowledge_completion=revision >= bootstrap_v5.KNOWLEDGE_COMPLETION,
                document_management=revision >= bootstrap_v5.DOCUMENT_MANAGEMENT,
                confidential_view=revision >= bootstrap_v5.CONFIDENTIAL_VIEW,
                task_center=revision >= bootstrap_v5.TASK_CENTER,
                document_retrieval=revision >= bootstrap_v5.DOCUMENT_RETRIEVAL):
            return result("DATABASE_INCOMPATIBLE", "DATABASE_RUNTIME_PERMISSION_REQUIRED", revision)
        return result("DATABASE_READY", revision=revision, action="reuse")
    permissions = (await conn.execute(text("""
        SELECT bool_and(CASE WHEN c.relkind='S' THEN has_sequence_privilege(c.oid, 'USAGE')
                             ELSE has_table_privilege(c.oid, 'SELECT')
                                  AND (c.relname='alembic_version' OR (has_table_privilege(c.oid, 'INSERT')
                                  AND has_table_privilege(c.oid, 'UPDATE') AND has_table_privilege(c.oid, 'DELETE'))) END) AS usable,
               bool_and(pg_has_role(c.relowner, 'USAGE')) AS owns
        FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname='public' AND c.relkind IN ('r','p','S')
    """))).mappings().one()
    if not permissions["usable"]:
        return result("DATABASE_INCOMPATIBLE", "DATABASE_RUNTIME_PERMISSION_REQUIRED", revision)
    if revision != head:
        if not facts["schema_create"] or not permissions["owns"]:
            return result("DATABASE_INCOMPATIBLE", "DATABASE_MIGRATION_PERMISSION_REQUIRED", revision)
        return result("MIGRATION_REQUIRED", revision=revision, action="migrate")
    return result("DATABASE_READY", revision=revision, action="reuse")


def connection_error(error: Exception) -> str:
    if isinstance(error, BootstrapError):
        return str(error)
    sqlstate = getattr(getattr(error, "orig", error), "sqlstate", "") or ""
    if sqlstate in {"28P01", "28000"}:
        return "DATABASE_AUTH_FAILED"
    if sqlstate == "3D000":
        return "DATABASE_NOT_FOUND"
    if isinstance(error, ssl.SSLError) or "ssl" in str(error).lower() or "certificate" in str(error).lower():
        return "DATABASE_TLS_FAILED"
    if sqlstate == "42501":
        return "DATABASE_SCHEMA_PERMISSION_REQUIRED"
    return "DATABASE_CONNECTION_FAILED"


async def inspect_read_only(engine, *, migration=False) -> Inspection:
    try:
        async with asyncio.timeout(7), engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            await conn.execute(text("SET LOCAL statement_timeout = 4000"))
            return await inspect_connection(conn, migration=migration)
    except (BootstrapError, DBAPIError, OSError, TimeoutError, asyncpg.PostgresError) as error:
        return Inspection("DATABASE_UNREACHABLE", connection_error(error))


def migrate(connection, *, initialize_empty=False) -> None:
    if connection.scalar(text("SELECT current_database()")) == bootstrap_v5.V5_DB:
        raise BootstrapError("DATABASE_S7_PUBLICATION_GATED")
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["connection"] = connection
    cfg.attributes["initialize_empty_bootstrap"] = initialize_empty
    command.upgrade(cfg, schema_contract()[0])

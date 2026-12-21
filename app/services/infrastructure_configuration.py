"""S3 proof, provisioning and operation-scoped infrastructure resolution."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import hmac
import json
from time import time
from urllib.parse import urlsplit

import asyncpg
from pydantic import SecretStr
from sqlalchemy import text

from app.db import bootstrap_postgres
from app.db.bootstrap_runtime import bootstrap_store
from app.db.bootstrap_store import BootstrapError
from app.schemas.dynamic_configuration import ConfigurationError, Replace
from app.schemas.infrastructure import INFRA_SCHEMAS, INFRA_SCHEMA_VERSION
from app.services.dynamic_configuration import CONFIG_LOCK_DOMAIN, _settings, get_dynamic_configuration
from app.services.infrastructure_clients import active_infrastructure, authorize, milvus_client, minio_client, owned_resources


STORAGE_GUARD = 4209411103


def service_id(service):
    if service not in INFRA_SCHEMAS:
        raise ConfigurationError("INFRASTRUCTURE_SERVICE_UNKNOWN", 404)
    return f"infrastructure.{service}"


def parse_draft(service, draft):
    try:
        record = _settings(service_id(service), INFRA_SCHEMA_VERSION, draft.settings)
    except ConfigurationError as exc:
        if str(exc) == "CONFIGURATION_INVALID":
            raise ConfigurationError(str(exc), 422) from None
        raise
    if service == "mineru" and any(isinstance(action, Replace) for action in draft.credentials.values()):
        raise ConfigurationError("INFRASTRUCTURE_MINERU_AUTH_UNSUPPORTED", 422)
    return record


def _proof(key, service, record, draft, actor, kind, expires):
    credentials = {slot: [entry.action, entry.value.get_secret_value() if isinstance(entry, Replace) else None]
                   for slot, entry in draft.credentials.items()}
    payload = [service, record.model_dump(mode="json"), draft.expected_revision, actor, kind, expires, credentials]
    return f"{kind}.{expires}." + hmac.new(key, json.dumps(payload, sort_keys=True).encode(), sha256).hexdigest()


def verify_proof(key, service, record, draft, actor, kind):
    try:
        claim, expires, _ = (draft.proof or "").split(".")
        expires = int(expires)
        if claim == kind and expires >= time() and hmac.compare_digest(draft.proof, _proof(key, service, record, draft, actor, kind, expires)):
            return
    except (TypeError, ValueError):
        pass
    raise ConfigurationError("INFRASTRUCTURE_RETEST_REQUIRED", 409)


async def _check_mineru(record, target):
    from app.services.infrastructure_clients import PinnedMineruTransport
    import httpx

    async with httpx.AsyncClient(base_url=str(record.endpoint), transport=PinnedMineruTransport(target),
                                 timeout=min(record.timeout_seconds, 8), follow_redirects=False, trust_env=False) as client:
        result = await client.get("/health")
        result.raise_for_status()
        health = result.json()
        if health.get("status") != "healthy":
            raise ConfigurationError("INFRASTRUCTURE_MINERU_UNHEALTHY")
    if record.vlm_server_url is not None:
        server = await authorize("mineru_vlm", record.vlm_server_url)
        async with httpx.AsyncClient(base_url=str(record.vlm_server_url), transport=PinnedMineruTransport(server),
                                     timeout=min(record.timeout_seconds, 8), follow_redirects=False, trust_env=False) as client:
            models = await client.get("/v1/models")
            models.raise_for_status()
            entries = models.json().get("data")
            if not isinstance(entries, list) or not any(isinstance(m, dict) and m.get("id") for m in entries):
                raise ConfigurationError("INFRASTRUCTURE_MINERU_VLM_UNAVAILABLE", 422)
    return {"healthy": True, "parsing_verified": False}


def _check_minio(record, target, credentials, provision=False):
    client, pool = minio_client(target, record.buckets, credentials, min(record.timeout_seconds, 8))
    try:
        missing = []
        for bucket in record.buckets:
            if not client.bucket_exists(bucket):
                if not provision:
                    missing.append(bucket)
                    continue
                try:
                    client.make_bucket(bucket)
                except Exception as error:
                    if getattr(error, "code", None) != "BucketAlreadyOwnedByYou":
                        raise
            next(iter(client.list_objects(bucket)), None)
        return {"missing": missing, "read": not missing, "write_verified": False}
    finally:
        pool.clear()


def _check_milvus(record, target, credentials, provision=False):
    limit = min(record.timeout_seconds, 8)
    if provision:
        admin = milvus_client(target, record, credentials, administration=True)
        try:
            if record.database not in admin.list_databases(timeout=limit):
                admin.create_database(record.database, timeout=limit)
        finally:
            admin.close()
    try:
        client = milvus_client(target, record.model_copy(update={"timeout_seconds": limit}), credentials)
        try:
            collections = client.list_collections(timeout=limit)
            return {"missing": [], "read": True, "collection_count": len(collections), "write_verified": False}
        finally:
            client.close()
    except Exception as error:
        # Only a confirmed missing business database can authorize initialization.
        description = str(error).lower()
        if not provision and "database" in description and ("not found" in description or "not exist" in description):
            return {"missing": [record.database], "read": False, "write_verified": False}
        raise


async def probe(service, record, credentials, *, provision=False, target=None):
    owned_resources(record)
    target = target or await authorize(service, record.endpoint)
    try:
        if service == "mineru":
            return await _check_mineru(record, target)
        check = _check_minio if service == "minio" else _check_milvus
        return await asyncio.to_thread(check, record, target, credentials, provision)
    except ConfigurationError:
        raise
    except Exception as error:
        detail = str(error).lower()
        if any(term in detail for term in ("tls", "ssl", "certificate", "hostname")):
            raise ConfigurationError("INFRASTRUCTURE_TLS_FAILED", 422) from None
        if any(term in detail for term in ("unauth", "authenticat", "accessdenied", "access denied", "signature", "invalidaccesskey", "permission")):
            raise ConfigurationError("INFRASTRUCTURE_AUTH_OR_PERMISSION_FAILED", 422) from None
        raise ConfigurationError("INFRASTRUCTURE_CONNECTION_FAILED") from None


async def draft_probe(service, draft, actor, signing_key, *, provision=False):
    record = parse_draft(service, draft)
    if provision:
        if service == "mineru":
            raise ConfigurationError("INFRASTRUCTURE_PROVISION_UNSUPPORTED", 422)
        verify_proof(signing_key, service, record, draft, actor, "missing")
    owned_resources(record)
    target = await authorize(service, record.endpoint)
    store = get_dynamic_configuration()
    config_id = service_id(service)
    if provision:
        # Serialize with both other replicas and saves. Recheck revision under
        # the lock before any external side effect. Each create checks existence.
        async with store._transaction(write=True, timeout=95) as conn:
            locked = await conn.scalar(text("SELECT pg_try_advisory_xact_lock(:domain,hashtext(:id))"),
                                       {"domain": CONFIG_LOCK_DOMAIN, "id": config_id})
            if not locked:
                raise ConfigurationError("INFRASTRUCTURE_PROVISION_BUSY", 409)
            credentials = await store.credentials_for_draft(conn, config_id, draft, record)
            verify_proof(signing_key, service, record, draft, actor, "missing")
            await _audit_provision(service, actor, draft.expected_revision, "resource_initialize_started", True)
            try:
                result = await probe(service, record, credentials, provision=True, target=target)
            except ConfigurationError as exc:
                await _audit_provision(service, actor, draft.expected_revision, "resource_initialize_finished", False, str(exc))
                raise
            await _audit_provision(service, actor, draft.expected_revision, "resource_initialize_finished", True)
            return result
    credentials = await store.draft_credentials(config_id, draft, record)
    result = await probe(service, record, credentials, target=target)
    kind = "missing" if result.get("missing") else "ready"
    return {**result, "proof": _proof(signing_key, service, record, draft, actor, kind, int(time()) + 300)}


async def _audit_provision(service, actor, revision, event, success, error=None):
    from app.core.config import get_settings
    from app.services.credential_management import record_audit_event

    await asyncio.to_thread(record_audit_event, actor=actor, service=service_id(service), operation=event,
                            config_revision=str(revision), success=success, error_code=error,
                            data_dir=get_settings().DATA_DIR)


def storage_identity(service, settings):
    fields = {"minio": ("endpoint", "originals_bucket", "artifacts_bucket", "assets_bucket"),
              "milvus": ("endpoint", "database")}.get(service, ())
    return tuple(settings.get(name) for name in fields)


async def impact(conn, service):
    tables = ("documents", "document_artifacts", "source_files", "knowledge_base_vector_indexes") if service == "minio" else ("knowledge_base_vector_indexes",)
    queries = [(table, f"SELECT count(*) FROM {table}") for table in tables]
    queries += [("processing_pending", "SELECT count(*) FROM processing_runs WHERE status IN ('queued','running')"),
                ("active_processing_leases", "SELECT count(*) FROM processing_runs WHERE lease_expires_at > now()"),
                ("index_pending", "SELECT count(*) FROM vector_index_jobs WHERE status IN ('queued','running')"),
                ("rebuild_pending", "SELECT count(*) FROM knowledge_base_embedding_rebuilds WHERE status IN ('queued','running')"),
                ("auto_index_pending", "SELECT count(*) FROM auto_index_requests WHERE status IN ('pending','waiting','linked')")]
    return {name: (await conn.execute(text(query))).scalar_one() for name, query in queries}


async def eligible_vector_job(conn, settings, table):
    from app.services.model_directory import DirectoryError, resolve_locked_model
    from app.services.model_registry import ModelError

    if table not in {"vector_index_jobs", "knowledge_base_embedding_rebuilds"}:
        raise ValueError("Unknown vector queue")
    from app.services.provider_configuration import provider_reachable

    checked = {}
    refused = []
    while True:
        rows = (await conn.execute(text(f"""
            SELECT id,config FROM {table} WHERE status IN ('queued','running')
              AND NOT (id = ANY(CAST(:refused AS uuid[])))
            ORDER BY (status='running') DESC,created_at,id FOR UPDATE SKIP LOCKED LIMIT 20
        """), {"refused": refused})).mappings().all()
        if not rows:
            return None
        for row in rows:
            refused.append(row["id"])
            try:
                model = await resolve_locked_model(conn, settings, row["config"], "embedding")
            except (DirectoryError, ModelError):
                continue
            if await provider_reachable(model, checked):
                return row["id"]


class StorageImpactError(ConfigurationError):
    def __init__(self, counts):
        super().__init__("INFRASTRUCTURE_STORAGE_IN_USE", 409)
        self.counts = counts


def save_policy(service, draft, actor, signing_key):
    async def validate(conn, record, before, old_schema):
        if service == "mineru" and record.vlm_server_url is not None and not record.enabled:
            await authorize("mineru_vlm", record.vlm_server_url)
        if service in {"minio", "milvus"} and storage_identity(service, record.model_dump(mode="json")) != storage_identity(service, before):
            if not (await conn.execute(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": STORAGE_GUARD})).scalar_one():
                raise ConfigurationError("INFRASTRUCTURE_STORAGE_BUSY", 409)
            counts = await impact(conn, service)
            if any(counts.values()):
                raise StorageImpactError(counts)
        if record.enabled:
            owned_resources(record)
            verify_proof(signing_key, service, record, draft, actor, "ready")
    return validate


@dataclass
class Operation:
    settings: object
    services: dict = field(default_factory=dict)
    pools: list = field(default_factory=list)
    cached_minio: object = None

    def minio(self):
        if "minio" not in self.services:
            raise ConfigurationError("INFRASTRUCTURE_MINIO_REQUIRED")
        if self.cached_minio is None:
            config, target = self.services["minio"]
            self.cached_minio, pool = minio_client(target, config.settings.buckets, config.credentials, config.settings.timeout_seconds)
            self.pools.append(pool)
        return self.cached_minio

    def milvus(self):
        if "milvus" not in self.services:
            raise ConfigurationError("INFRASTRUCTURE_MILVUS_REQUIRED")
        config, target = self.services["milvus"]
        return milvus_client(target, config.settings, config.credentials)


@asynccontextmanager
async def operation(services, *, protect=True, verify=False, exclusive=False):
    from app.core.config import get_settings, scoped_runtime_settings

    store = bootstrap_store()
    if not store.managed:
        yield get_settings()
        return
    guard = None
    scoped = Operation(get_settings())
    settings_token = None
    runtime_token = None
    try:
        if protect:
            try:
                pair = store.load()
                if pair is None:
                    raise ConfigurationError("INFRASTRUCTURE_DATABASE_REQUIRED")
                guard = await bootstrap_postgres.connect(*pair, command_timeout=5)
                lock = "SELECT pg_try_advisory_lock($1)" if exclusive else "SELECT pg_try_advisory_lock_shared($1)"
                acquired = await guard.fetchval(lock, STORAGE_GUARD)
            except (OSError, TimeoutError, BootstrapError, asyncpg.PostgresError):
                raise ConfigurationError("INFRASTRUCTURE_DATABASE_REQUIRED") from None
            if not acquired:
                raise ConfigurationError("INFRASTRUCTURE_STORAGE_BUSY", 409)
        service_store = get_dynamic_configuration()
        updates = {"MINIO_ENDPOINT": "", "MINIO_PUBLIC_BASE_URL": "", "CDP_MILVUS_URI": "", "MINERU_API_BASE_URL": "",
                   "MINERU_BACKEND": "", "MINERU_VLM_SERVER_URL": "",
                   "MINIO_ACCESS_KEY": SecretStr(""), "MINIO_SECRET_KEY": SecretStr(""), "CDP_MILVUS_TOKEN": SecretStr("")}
        for name in services:
            try:
                config = await service_store.resolve(service_id(name))
                if config.reference.schema_version != INFRA_SCHEMA_VERSION:
                    raise ConfigurationError("INFRASTRUCTURE_UNVERIFIED")
                owned_resources(config.settings)
                if name == "mineru":
                    from app.services.model_egress import require_target
                    require_target("mineru", config.settings.endpoint)
                    if config.settings.vlm_server_url:
                        require_target("mineru_vlm", config.settings.vlm_server_url)
                target = await authorize(name, config.settings.endpoint)
                if verify and (await probe(name, config.settings, config.credentials, target=target)).get("missing"):
                    raise ConfigurationError("INFRASTRUCTURE_RESOURCE_MISSING")
            except ConfigurationError as exc:
                if str(exc) in {"CONFIGURATION_UNSET", "CONFIGURATION_DISABLED", "INFRASTRUCTURE_UNVERIFIED"}:
                    raise ConfigurationError(f"INFRASTRUCTURE_{name.upper()}_REQUIRED") from None
                raise
            scoped.services[name] = (config, target)
            cfg = config.settings
            if name == "minio":
                updates.update(MINIO_ENDPOINT=urlsplit(str(cfg.endpoint)).netloc, MINIO_SECURE=target.scheme == "https",
                               MINIO_ORIGINALS_BUCKET=cfg.originals_bucket, MINIO_ARTIFACTS_BUCKET=cfg.artifacts_bucket,
                               MINIO_BUCKET=cfg.assets_bucket)
            elif name == "milvus":
                updates.update(CDP_MILVUS_URI=str(cfg.endpoint), CDP_MILVUS_TIMEOUT_SECONDS=cfg.timeout_seconds)
            elif name == "mineru":
                if cfg.vlm_server_url is not None and not verify:
                    await authorize("mineru_vlm", cfg.vlm_server_url)
                updates.update(MINERU_API_BASE_URL=str(cfg.endpoint), MINERU_BACKEND=cfg.backend,
                               MINERU_VLM_SERVER_URL=str(cfg.vlm_server_url or "").rstrip("/"),
                               MINERU_HTTP_READ_TIMEOUT_SECONDS=cfg.timeout_seconds,
                               MINERU_HTTP_WRITE_TIMEOUT_SECONDS=cfg.timeout_seconds,
                               MINERU_POLL_INTERVAL_SECONDS=cfg.poll_interval_seconds,
                               MINERU_TASK_TIMEOUT_SECONDS=cfg.task_timeout_seconds)
        scoped.settings = scoped.settings.model_copy(update=updates)
        settings_token = active_infrastructure.set(scoped)
        runtime_token = scoped_runtime_settings.set(scoped.settings)
        yield scoped.settings
    finally:
        if runtime_token is not None:
            scoped_runtime_settings.reset(runtime_token)
        if settings_token is not None:
            active_infrastructure.reset(settings_token)
        for pool in scoped.pools:
            pool.clear()
        if guard is not None:
            try:
                await guard.close(timeout=2)
            finally:
                if not guard.is_closed():
                    guard.terminate()

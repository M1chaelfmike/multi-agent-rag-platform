"""Read-only probes for running deployment targets and validated candidate drafts."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from ipaddress import IPv4Address, IPv6Address, ip_address
import os
import socket
from time import perf_counter
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field
from sqlalchemy import text

from app.core.config_schema import sanitize_url
from app.schemas.chat import Contract
from app.services import connection_probe_store as probe_store, credential_management as creds, system_settings
from app.services.model_availability import DirectoryError
from app.services.model_registry import ModelError, bearer_headers, provider_model

_RESULTS: dict[str, dict[str, Any]] = {}
_LOCK = asyncio.Lock()
INFRASTRUCTURE = {"database", "minio", "milvus", "mineru"}
_BLOCKED_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "169.254.169.254",
    "fd00:ec2::254",
})
_SECURE_PG_SSL_MODES = frozenset({"require", "verify-ca", "verify-full"})

_ERROR_MESSAGES: dict[str, str] = {
    "SETTINGS_PROBE_TARGET_UNKNOWN": "未知的连接测试目标。",
    "SETTINGS_PROBE_IN_PROGRESS": "已有连接测试正在执行，请稍候重试。",
    "SETTINGS_PROBE_DESTINATION_INVALID": "目标地址格式或协议非法（不允许包含凭据、查询参数、片段或非法协议）。",
    "SETTINGS_PROBE_DNS_NOT_AUTHORIZED": "目标主机解析出的 IP 地址被安全策略拒绝（禁止链路本地、云元数据、多播、未指定地址，或云端 Provider 解析至非公网地址）。",
    "SETTINGS_PROBE_TARGET_NOT_AUTHORIZED": "目标地址不在当前部署配置或宿主机探测白名单（CDP_SETTINGS_PROBE_ALLOWED_HOSTS）中，已拒绝发起连接以防止内网扫描。",
    "SETTINGS_PROBE_SECRET_NOT_AUTHORIZED": "目标地址已变更或 TLS 降级，为防止现有凭据泄漏至未经授权的新端点，已拒绝发送已有凭据。请通过宿主机白名单（CDP_SETTINGS_PROBE_ALLOWED_HOSTS）授权，或待 UI-3 支持候选凭据后测试。",
    "SETTINGS_MILVUS_HOST_NOT_TRUSTED": "Milvus 明文（http/grpc）主机不在 trusted_http_hosts 受信任列表中。请在高级配置中显式加入该主机名，或改用 https:// / grpcs://。",
    "SETTINGS_DATABASE_IDENTITY_MISMATCH": "目标 PostgreSQL 的当前数据库或登录角色与配置不一致。",
    "SETTINGS_DATABASE_PASSWORD_MISSING": "缺少已授权的 PostgreSQL 密码凭据。",
    "SETTINGS_DATABASE_AUTH_FAILED": "PostgreSQL 认证失败，请检查用户名与候选密码是否正确。",
    "SETTINGS_SECRET_VALUE_REQUIRED": "更换凭据时必须输入非空的新凭据。",
    "SETTINGS_SECRET_TOO_LONG": "凭据长度超出允许上限。",
    "SETTINGS_SECRET_INVALID_CHARACTERS": "凭据不能包含换行符或空字符。",
    "SETTINGS_SECRET_MASK_REJECTED": "不能提交固定掩码占位符作为真实凭据。",
    "SETTINGS_SECRET_CLEAR_NOT_ALLOWED": "该服务不允许清空此必需凭据。",
    "SETTINGS_SECRET_CLEAR_CONFIRMATION_REQUIRED": "清除凭据需要明确确认。",
    "SETTINGS_MINIO_CREDENTIAL_PAIR_INCOMPLETE": "MinIO 认证需要完整的 Access Key 与 Secret Key 组合，不可仅替换其中一项或与旧凭据混用。",
    "SETTINGS_CREDENTIAL_TARGET_MISMATCH": "请求中包含了不属于当前测试目标的凭据字段。",
    "SETTINGS_CREDENTIAL_MODE_MISMATCH": "凭据模式与提交的凭据操作不匹配。",
    "SETTINGS_PROBE_TIMEOUT": "连接测试超时。",
    "SETTINGS_PROBE_FAILED": "连接测试失败，目标服务不可达或拒绝连接。",
    "PROVIDER_DISABLED": "该 Provider 当前处于禁用状态，无法执行连接测试。",
    "PROVIDER_NOT_CONFIGURED": "该 Provider 缺少必要的 Endpoint 或已配置凭据。",
    "PROVIDER_ENDPOINT_INVALID": "Provider Endpoint 地址无效或不受信任。",
    "CLOUD_PROVIDER_REQUIRES_HTTPS": "云端 Provider 必须使用 https:// 协议。",
    "SETTINGS_PROBE_HTTP_404": "目标服务已响应，但不支持非推理 /models 健康检查接口（系统未执行任何模型推理）。",
    "SETTINGS_PROBE_HTTP_405": "目标服务已响应，但不支持非推理 /models 健康检查接口（系统未执行任何模型推理）。",
}


class DraftProbeRequest(Contract):
    """Request contract for read-only draft connection testing.

    Supports both `existing` (currently deployed secret references) and `replacement`
    (short-lived in-memory candidate credentials used ONLY for this probe and never persisted).
    """

    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    changes: dict[str, Any] = Field(default_factory=dict, max_length=200)
    credential_mode: Literal["existing", "replacement"] = "existing"
    credentials: dict[str, creds.SecretAction] = Field(default_factory=dict, max_length=8)
    secret_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    history_restores: system_settings.HistoryRestores = Field(default_factory=dict, max_length=12)


def _error_message(code: str) -> str:
    if code in _ERROR_MESSAGES:
        return _ERROR_MESSAGES[code]
    if code.startswith("SETTINGS_PROBE_HTTP_"):
        return f"目标服务返回非 200 HTTP 状态码（{code}，系统禁止自动重定向）。"
    return "连接测试未通过，请核对目标地址、网络连通性与安全策略。"


def _service_type(target: str) -> str:
    if target == "database":
        return "postgresql"
    if target in {"minio", "milvus", "mineru"}:
        return target
    parts = target.split(".")
    if len(parts) == 3 and parts[2] == "retrieval":
        return "provider_retrieval"
    return "provider"


def _validate_target(bundle, target: str) -> tuple[str, list[str]]:
    parts = target.split(".")
    if target in INFRASTRUCTURE:
        return "infrastructure", parts
    if (
        len(parts) in {2, 3}
        and parts[0] == "provider"
        and parts[1] in bundle.provider_statuses
        and (len(parts) == 2 or parts[2] == "retrieval")
    ):
        return "providers", parts
    raise DirectoryError("SETTINGS_PROBE_TARGET_UNKNOWN", 404)


def _probe_allowed_hosts() -> set[tuple[str, int | None]]:
    """Parse host-side deployment allowlist `CDP_SETTINGS_PROBE_ALLOWED_HOSTS`.

    Supports comma-separated `host`, `host:port`, `[ipv6]`, or `[ipv6]:port`.
    Wildcards (`*`) and URLs with paths/userinfo are strictly rejected.
    """
    raw = os.environ.get("CDP_SETTINGS_PROBE_ALLOWED_HOSTS", "")
    allowed: set[tuple[str, int | None]] = set()
    for token in raw.split(","):
        entry = token.strip().lower()
        if not entry or "*" in entry:
            continue
        if any(ch in entry for ch in ("/", "@", "?", "#", " ", "\t", "\r", "\n")):
            continue
        parsed = urlsplit(f"http://{entry}")
        if not parsed.hostname:
            continue
        try:
            port = parsed.port
        except ValueError:
            continue
        if port is not None and not (1 <= port <= 65535):
            continue
        allowed.add((parsed.hostname.lower(), port))
    return allowed


def _is_host_allowlisted(host: str, port: int) -> bool:
    allowed = _probe_allowed_hosts()
    lowered = host.strip().lower()
    return (lowered, None) in allowed or (lowered, port) in allowed


def _is_disallowed_ip(ip: IPv4Address | IPv6Address, *, public: bool) -> bool:
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        return True
    if str(ip).lower() in _BLOCKED_METADATA_HOSTS:
        return True
    if public and not ip.is_global:
        return True
    return False


async def _resolve_and_vet_host(host: str, port: int, *, public: bool = False) -> list[IPv4Address | IPv6Address]:
    cleaned = (host or "").strip().lower()
    if not cleaned or cleaned in _BLOCKED_METADATA_HOSTS or not (1 <= port <= 65535):
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422)
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(cleaned, port, type=socket.SOCK_STREAM)
    except OSError:
        raise DirectoryError("SETTINGS_PROBE_FAILED", 422) from None
    ips = [ip_address(item[4][0]) for item in addresses if item[0] in {socket.AF_INET, socket.AF_INET6}]
    if not ips or any(_is_disallowed_ip(ip, public=public) for ip in ips):
        raise DirectoryError("SETTINGS_PROBE_DNS_NOT_AUTHORIZED", 422)
    return ips


def _authorize_draft_destination(
    *,
    runtime_dest: tuple[str, int, bool] | None,
    candidate_dest: tuple[str, int, bool],
    uses_existing_secret: bool,
) -> None:
    cand_host, cand_port, cand_secure = candidate_dest
    if runtime_dest is not None:
        rt_host, rt_port, rt_secure = runtime_dest
        same_host_port = (cand_host.lower(), cand_port) == (rt_host.lower(), rt_port)
        tls_downgraded = bool(rt_secure and not cand_secure)
        if same_host_port and not tls_downgraded:
            return
        if tls_downgraded and uses_existing_secret:
            raise DirectoryError("SETTINGS_PROBE_SECRET_NOT_AUTHORIZED", 422)
    if not _is_host_allowlisted(cand_host, cand_port):
        if uses_existing_secret:
            raise DirectoryError("SETTINGS_PROBE_SECRET_NOT_AUTHORIZED", 422)
        raise DirectoryError("SETTINGS_PROBE_TARGET_NOT_AUTHORIZED", 422)


def _parse_url_dest(raw_url: str, *, allow_grpc: bool = False) -> tuple[str, int, bool]:
    parsed = urlsplit(raw_url.strip())
    allowed = {"http", "https"} | ({"grpc", "grpcs"} if allow_grpc else set())
    if parsed.scheme not in allowed or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422)
    default_port = 443 if parsed.scheme in {"https", "grpcs"} else 80
    try:
        port = parsed.port or default_port
    except ValueError:
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422) from None
    return parsed.hostname.lower(), port, parsed.scheme in {"https", "grpcs"}


def _parse_minio_dest(endpoint: str, secure: bool) -> tuple[str, int, bool]:
    cleaned = (endpoint or "").strip()
    if not cleaned or "://" in cleaned or "/" in cleaned or "@" in cleaned or "?" in cleaned or "#" in cleaned:
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422)
    parsed = urlsplit(f"{'https' if secure else 'http'}://{cleaned}")
    if not parsed.hostname:
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422)
    try:
        port = parsed.port or (443 if secure else 80)
    except ValueError:
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422) from None
    return parsed.hostname.lower(), port, bool(secure)


async def postgres_identity(db):
    async with asyncio.timeout(6), db.engine.connect() as conn:
        await conn.execute(text("SET TRANSACTION READ ONLY"))
        row = (await conn.execute(text("SELECT current_database() AS name,current_user AS role"))).mappings().one()
        if (row["name"], row["role"]) != (db.settings.DATABASE_NAME, db.settings.DATABASE_USER):
            raise DirectoryError("SETTINGS_DATABASE_IDENTITY_MISMATCH", 409)
        revision = None
        if (await conn.execute(text("SELECT to_regclass('public.alembic_version') IS NOT NULL"))).scalar_one():
            revision = (await conn.execute(text("SELECT version_num FROM public.alembic_version"))).scalar_one_or_none()
        details: dict[str, Any] = {
            **row,
            "revision": revision,
            "schema_ready": bool(revision),
            "schema_status": "ready" if revision else "schema_not_ready",
        }
        if not revision:
            details["note"] = "数据库连接成功，但应用 Schema 尚未就绪；连接成功不代表可直接替换现有生产数据源。"
        return details


async def _postgres_draft_probe(db_settings, pinned_ip: IPv4Address | IPv6Address) -> dict[str, Any]:
    import asyncpg

    password = db_settings.DATABASE_PASSWORD.get_secret_value()
    if not password:
        raise DirectoryError("SETTINGS_DATABASE_PASSWORD_MISSING", 422)
    ssl_mode = db_settings.DATABASE_SSL_MODE or None
    # Pin vetted IP for non-verify-full modes; preserve hostname SNI/cert verification for verify-full.
    connect_host = db_settings.DATABASE_HOST if ssl_mode == "verify-full" else str(pinned_ip)
    try:
        conn = await asyncpg.connect(
            host=connect_host,
            port=db_settings.DATABASE_PORT,
            user=db_settings.DATABASE_USER,
            password=password,
            database=db_settings.DATABASE_NAME,
            timeout=min(float(db_settings.DATABASE_CONNECT_TIMEOUT_SECONDS), 5.0),
            ssl=ssl_mode,
            server_settings={"default_transaction_read_only": "on"},
        )
    except asyncpg.InvalidPasswordError:
        raise DirectoryError("SETTINGS_DATABASE_AUTH_FAILED", 422) from None
    except asyncpg.InvalidAuthorizationSpecificationError:
        raise DirectoryError("SETTINGS_DATABASE_AUTH_FAILED", 422) from None
    try:
        async with conn.transaction(readonly=True):
            row = await conn.fetchrow("SELECT current_database() AS name, current_user AS role")
            if row is None or (row["name"], row["role"]) != (db_settings.DATABASE_NAME, db_settings.DATABASE_USER):
                raise DirectoryError("SETTINGS_DATABASE_IDENTITY_MISMATCH", 409)
            has_alembic = await conn.fetchval("SELECT to_regclass('public.alembic_version') IS NOT NULL")
            revision = await conn.fetchval("SELECT version_num FROM public.alembic_version") if has_alembic else None
        details: dict[str, Any] = {
            "host": db_settings.DATABASE_HOST,
            "port": db_settings.DATABASE_PORT,
            "name": row["name"],
            "role": row["role"],
            "ssl_mode": db_settings.DATABASE_SSL_MODE or "default",
            "revision": revision,
            "schema_ready": bool(revision),
            "schema_status": "ready" if revision else "schema_not_ready",
        }
        if not revision:
            details["note"] = "数据库连接成功，但应用 Schema 尚未就绪；连接成功不代表可直接替换现有生产数据源。"
        return details
    finally:
        await conn.close()


async def _safe_get(base, route, headers, *, public=False):
    url = httpx.URL(f"{base.rstrip('/')}/{route}")
    parsed = urlsplit(str(url))
    if url.scheme not in {"http", "https"} or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422)
    port = url.port or (443 if url.scheme == "https" else 80)
    ips = await _resolve_and_vet_host(url.host, port, public=public)
    # Bind the actual connection to the vetted address. Preserve HTTP Host and TLS hostname verification.
    endpoint = url.copy_with(host=str(ips[0]))
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=6) as client:
        async with client.stream("GET", endpoint, headers={**headers, "Host": parsed.netloc},
                                 extensions={"sni_hostname": url.host}) as response:
            if response.status_code != 200:
                raise DirectoryError(f"SETTINGS_PROBE_HTTP_{response.status_code}", 422)
    return {"http_status": 200}


def _minio(settings, *, pinned_ip: str | None = None):
    from minio import Minio
    import urllib3

    class PinnedHTTPConnection(urllib3.connection.HTTPConnection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if pinned_ip:
                self._dns_host = pinned_ip

    class PinnedHTTPSConnection(urllib3.connection.HTTPSConnection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if pinned_ip:
                self._dns_host = pinned_ip

    class PinnedHTTPPool(urllib3.HTTPConnectionPool):
        ConnectionCls = PinnedHTTPConnection

    class PinnedHTTPSPool(urllib3.HTTPSConnectionPool):
        ConnectionCls = PinnedHTTPSConnection

    class ProbePool(urllib3.PoolManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pool_classes_by_scheme = {"http": PinnedHTTPPool, "https": PinnedHTTPSPool}

        def urlopen(self, method, url, redirect=False, **kwargs):
            if method not in {"GET", "HEAD"} or urlsplit(url).netloc != settings.MINIO_ENDPOINT:
                raise DirectoryError("SETTINGS_PROBE_DESTINATION_INVALID", 422)
            return super().urlopen(method, url, redirect=False, **kwargs)

    pool = ProbePool(retries=False, timeout=urllib3.Timeout(total=4), cert_reqs="CERT_REQUIRED")
    try:
        access_key = settings.MINIO_ACCESS_KEY.get_secret_value()
        secret_key = settings.MINIO_SECRET_KEY.get_secret_value()
        client = Minio(settings.MINIO_ENDPOINT, access_key=access_key,
                       secret_key=secret_key, secure=settings.MINIO_SECURE,
                       http_client=pool)
        buckets = tuple(dict.fromkeys((settings.MINIO_ORIGINALS_BUCKET, settings.MINIO_ARTIFACTS_BUCKET,
                                      settings.MINIO_BUCKET)))
        return {
            "endpoint": settings.MINIO_ENDPOINT,
            "secure": bool(settings.MINIO_SECURE),
            "auth_configured": bool(access_key and secret_key),
            "buckets": {bucket: client.bucket_exists(bucket) for bucket in buckets},
        }
    finally:
        pool.clear()


def _milvus(settings):
    from pymilvus import MilvusClient

    token = settings.CDP_MILVUS_TOKEN.get_secret_value()
    timeout = min(float(getattr(settings, "CDP_MILVUS_TIMEOUT_SECONDS", 4.0) or 4.0), 4.0)
    client = MilvusClient(uri=settings.CDP_MILVUS_URI, token=token, timeout=timeout)
    try:
        parsed = urlsplit(settings.CDP_MILVUS_URI)
        return {
            "uri": sanitize_url(settings.CDP_MILVUS_URI),
            "scheme": parsed.scheme,
            "auth_configured": bool(token),
            "collections": len(client.list_collections(timeout=timeout)),
        }
    finally:
        client.close()


def _resolve_candidate_provider_probe(bundle, provider: str, purpose: str) -> tuple[str, str, str]:
    """Resolve (endpoint, token, kind) from a candidate bundle without reading global singletons."""
    settings = bundle.settings
    entry = settings._provider_entries.get(provider)
    if entry is None:
        raise DirectoryError("SETTINGS_PROBE_TARGET_UNKNOWN", 404)
    if not entry.enabled:
        raise ModelError("PROVIDER_DISABLED")
    if purpose not in entry.supported_capabilities:
        raise ModelError("PROVIDER_CAPABILITY_UNSUPPORTED")
    prefix = f"providers.{provider}"
    secret_values = settings._provider_secrets
    endpoint = entry.base_url
    token = secret_values.get(f"{prefix}.auth")
    if purpose == "embedding":
        token = secret_values.get(f"{prefix}.embedding_auth") or token
    if purpose in {"embedding", "reranker"} and entry.retrieval_override and entry.retrieval_override.base_url:
        endpoint = entry.retrieval_override.base_url
        token = secret_values.get(f"{prefix}.retrieval_override.auth")
    token_value = token.get_secret_value() if token is not None else ""
    if not endpoint or (not entry.auth.optional and not token_value):
        raise ModelError("PROVIDER_NOT_CONFIGURED")
    _parse_url_dest(endpoint)
    if entry.kind == "cloud" and not endpoint.lower().startswith("https://"):
        raise ModelError("CLOUD_PROVIDER_REQUIRES_HTTPS")
    return endpoint.rstrip("/"), token_value, entry.kind


def _runtime_target_dest(bundle, target: str, parts: list[str]) -> tuple[str, int, bool] | None:
    settings = bundle.settings
    try:
        if target == "database":
            db = bundle.database_settings
            return db.DATABASE_HOST.lower(), int(db.DATABASE_PORT), db.DATABASE_SSL_MODE in _SECURE_PG_SSL_MODES
        if target == "minio":
            return _parse_minio_dest(settings.MINIO_ENDPOINT, settings.MINIO_SECURE)
        if target == "milvus":
            return _parse_url_dest(settings.CDP_MILVUS_URI, allow_grpc=True)
        if target == "mineru":
            return _parse_url_dest(settings.MINERU_API_BASE_URL)
        provider = parts[1]
        entry = settings._provider_entries.get(provider)
        if entry is None:
            return None
        if len(parts) == 3:
            raw_url = (entry.retrieval_override.base_url if entry.retrieval_override else "") or entry.base_url
        else:
            raw_url = entry.base_url
        if not raw_url:
            return None
        return _parse_url_dest(raw_url)
    except DirectoryError:
        return None


def _build_probe_response(
    *,
    mode: Literal["current", "draft"],
    target: str,
    status: str,
    latency_ms: float,
    details: dict[str, Any] | None = None,
    error: str | None = None,
    credential_mode: Literal["existing", "replacement"] | None = None,
    credential_actions: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": status,
        "mode": mode,
        "draft": mode == "draft",
        "target": target,
        "service_type": _service_type(target),
        "latency_ms": latency_ms,
        "checked_at": datetime.now(timezone.utc),
    }
    if credential_mode is not None:
        payload["credential_mode"] = credential_mode
    if credential_actions:
        payload["credential_actions"] = dict(credential_actions)
    if details is not None:
        payload["details"] = details
    if error is not None:
        payload["error"] = error
        payload["error_message"] = _error_message(error)
    return payload


async def test_connection(bundle, database_manager, target: str) -> dict[str, Any]:
    """Read-only connection probe using ONLY the running (effective) configuration."""
    settings = bundle.settings
    _, parts = _validate_target(bundle, target)
    if _LOCK.locked():
        raise DirectoryError("SETTINGS_PROBE_IN_PROGRESS", 409)
    async with _LOCK:
        started = perf_counter()
        try:
            async with asyncio.timeout(8):
                if target == "database":
                    details = await postgres_identity(database_manager())
                elif target == "minio":
                    host, port, _ = _parse_minio_dest(settings.MINIO_ENDPOINT, settings.MINIO_SECURE)
                    ips = await _resolve_and_vet_host(host, port, public=False)
                    details = await asyncio.to_thread(_minio, settings, pinned_ip=str(ips[0]))
                elif target == "milvus":
                    system_settings.check_milvus_uri_trust(bundle)
                    host, port, _ = _parse_url_dest(settings.CDP_MILVUS_URI, allow_grpc=True)
                    await _resolve_and_vet_host(host, port, public=False)
                    details = await asyncio.to_thread(_milvus, settings)
                elif target == "mineru":
                    res = await _safe_get(settings.MINERU_API_BASE_URL, "health", {})
                    details = {"endpoint": sanitize_url(settings.MINERU_API_BASE_URL), **res}
                else:
                    provider = parts[1]
                    purpose = "embedding" if len(parts) == 3 else "chat"
                    model = provider_model(settings, provider, purpose, "")
                    kind = bundle.provider_statuses[provider].kind
                    res = await _safe_get(model.endpoint, "models", bearer_headers(model.token.get_secret_value()),
                                          public=kind == "cloud")
                    details = {
                        "endpoint": sanitize_url(model.endpoint),
                        "provider_kind": kind,
                        "check_type": "non_inference_models_list",
                        "limitation": "仅验证非推理端点可达与认证状态，未验证模型推理能力；请在模型中心执行主动 Verify。",
                        **res,
                    }
            status = "missing_buckets" if target == "minio" and not all(details["buckets"].values()) else "ok"
            result = _build_probe_response(
                mode="current", target=target, status=status,
                latency_ms=round((perf_counter() - started) * 1000, 1), details=details,
            )
        except DirectoryError as exc:
            result = _build_probe_response(
                mode="current", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error=str(exc),
            )
        except ModelError as exc:
            result = _build_probe_response(
                mode="current", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error=str(exc),
            )
        except (TimeoutError, httpx.TimeoutException):
            result = _build_probe_response(
                mode="current", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error="SETTINGS_PROBE_TIMEOUT",
            )
        except Exception:
            result = _build_probe_response(
                mode="current", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error="SETTINGS_PROBE_FAILED",
            )
        persisted = probe_store.save_probe_result(bundle, target, result)
        _RESULTS[target] = persisted
        return persisted


async def test_draft_connection(runtime_bundle, target: str, request: DraftProbeRequest) -> dict[str, Any]:
    """Read-only connection probe using a validated candidate configuration draft.

    Supports both existing secret references and short-lived in-memory candidate
    credentials (`credential_mode="replacement"`). Never persists YAML or secrets,
    never mutates running pools/clients, never writes to `latest_probes()`, and
    never sends secrets to unauthorized endpoints.
    """
    section, parts = _validate_target(runtime_bundle, target)
    draft_model = system_settings.Draft(revision=request.revision, changes=request.changes,
                                        secret_revision=request.secret_revision)
    # 1. Validate non-secret candidate changes BEFORE acquiring lock or making any network call.
    current, prelim_bundle, _ = await asyncio.to_thread(
        system_settings.build_candidate,
        runtime_bundle,
        section,
        draft_model,
        enforce_milvus_trust=False,
        enforce_single_file_rule=False,
    )
    if request.history_restores:
        from app.services.config_history import validate_recovery

        await asyncio.to_thread(validate_recovery, current, section, request.history_restores,
                                request.credentials, request.changes, secret_revision=request.secret_revision, target=target,
                                candidate=prelim_bundle)
    rt_dest = _runtime_target_dest(runtime_bundle, target, parts)
    prelim_dest = _runtime_target_dest(prelim_bundle, target, parts)
    dest_changed = (
        rt_dest is None
        or prelim_dest is None
        or (prelim_dest[0].lower(), prelim_dest[1]) != (rt_dest[0].lower(), rt_dest[1])
        or bool(rt_dest[2] and not prelim_dest[2])
    )
    # 2. Validate candidate credential actions & build in-memory overrides ONLY for this probe.
    secret_overrides, action_summary = creds.validate_secret_actions_for_probe(
        prelim_bundle,
        target=target,
        credential_mode=request.credential_mode,
        credentials=request.credentials,
        destination_changed=dest_changed,
    )
    if secret_overrides:
        _, candidate_bundle, _ = await asyncio.to_thread(
            system_settings.build_candidate,
            runtime_bundle,
            section,
            draft_model,
            enforce_milvus_trust=False,
            enforce_single_file_rule=False,
            overrides=secret_overrides,
        )
    else:
        candidate_bundle = prelim_bundle

    if _LOCK.locked():
        raise DirectoryError("SETTINGS_PROBE_IN_PROGRESS", 409)

    def _uses_existing(logical_names: tuple[str, ...]) -> bool:
        for lname in logical_names:
            if action_summary.get(lname, "unchanged") != "unchanged":
                continue
            status = candidate_bundle.secret_statuses.get(lname)
            if status is not None and status.configured:
                return True
        return False

    async with _LOCK:
        started = perf_counter()
        cand_settings = candidate_bundle.settings
        try:
            async with asyncio.timeout(8):
                if target == "database":
                    db_settings = candidate_bundle.database_settings
                    cand_dest = (
                        db_settings.DATABASE_HOST.lower(),
                        int(db_settings.DATABASE_PORT),
                        db_settings.DATABASE_SSL_MODE in _SECURE_PG_SSL_MODES,
                    )
                    _authorize_draft_destination(
                        runtime_dest=rt_dest,
                        candidate_dest=cand_dest,
                        uses_existing_secret=_uses_existing(("infrastructure.database.password",)),
                    )
                    ips = await _resolve_and_vet_host(db_settings.DATABASE_HOST, int(db_settings.DATABASE_PORT), public=False)
                    details = await _postgres_draft_probe(db_settings, ips[0])
                elif target == "minio":
                    cand_dest = _parse_minio_dest(cand_settings.MINIO_ENDPOINT, cand_settings.MINIO_SECURE)
                    _authorize_draft_destination(
                        runtime_dest=rt_dest,
                        candidate_dest=cand_dest,
                        uses_existing_secret=_uses_existing((
                            "infrastructure.minio.access_key",
                            "infrastructure.minio.secret_key",
                        )),
                    )
                    ips = await _resolve_and_vet_host(cand_dest[0], cand_dest[1], public=False)
                    details = await asyncio.to_thread(_minio, cand_settings, pinned_ip=str(ips[0]))
                elif target == "milvus":
                    system_settings.check_milvus_uri_trust(candidate_bundle)
                    cand_dest = _parse_url_dest(cand_settings.CDP_MILVUS_URI, allow_grpc=True)
                    _authorize_draft_destination(
                        runtime_dest=rt_dest,
                        candidate_dest=cand_dest,
                        uses_existing_secret=_uses_existing(("infrastructure.milvus.token",)),
                    )
                    await _resolve_and_vet_host(cand_dest[0], cand_dest[1], public=False)
                    details = await asyncio.to_thread(_milvus, cand_settings)
                elif target == "mineru":
                    cand_dest = _parse_url_dest(cand_settings.MINERU_API_BASE_URL)
                    _authorize_draft_destination(
                        runtime_dest=rt_dest, candidate_dest=cand_dest, uses_existing_secret=False,
                    )
                    res = await _safe_get(cand_settings.MINERU_API_BASE_URL, "health", {}, public=False)
                    details = {"endpoint": sanitize_url(cand_settings.MINERU_API_BASE_URL), **res}
                else:
                    provider = parts[1]
                    purpose = "embedding" if len(parts) == 3 else "chat"
                    endpoint, token, kind = _resolve_candidate_provider_probe(candidate_bundle, provider, purpose)
                    cand_dest = _parse_url_dest(endpoint)
                    entry = cand_settings._provider_entries[provider]
                    if len(parts) == 3 and entry.retrieval_override and entry.retrieval_override.base_url:
                        secret_names = (f"providers.{provider}.retrieval_override.auth",)
                    elif len(parts) == 3:
                        secret_names = (f"providers.{provider}.embedding_auth", f"providers.{provider}.auth")
                    else:
                        secret_names = (f"providers.{provider}.auth",)
                    _authorize_draft_destination(
                        runtime_dest=rt_dest,
                        candidate_dest=cand_dest,
                        uses_existing_secret=bool(token) and _uses_existing(secret_names),
                    )
                    res = await _safe_get(endpoint, "models", bearer_headers(token), public=kind == "cloud")
                    details = {
                        "endpoint": sanitize_url(endpoint),
                        "provider_kind": kind,
                        "check_type": "non_inference_models_list",
                        "limitation": "仅验证非推理端点可达与认证状态，未验证模型推理能力；请在模型中心执行主动 Verify。",
                        **res,
                    }
            status = "missing_buckets" if target == "minio" and not all(details["buckets"].values()) else "ok"
            return _build_probe_response(
                mode="draft", target=target, status=status,
                latency_ms=round((perf_counter() - started) * 1000, 1), details=details,
                credential_mode=request.credential_mode, credential_actions=action_summary,
            )
        except DirectoryError as exc:
            return _build_probe_response(
                mode="draft", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error=str(exc),
                credential_mode=request.credential_mode, credential_actions=action_summary,
            )
        except ModelError as exc:
            return _build_probe_response(
                mode="draft", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error=str(exc),
                credential_mode=request.credential_mode, credential_actions=action_summary,
            )
        except (TimeoutError, httpx.TimeoutException):
            return _build_probe_response(
                mode="draft", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error="SETTINGS_PROBE_TIMEOUT",
                credential_mode=request.credential_mode, credential_actions=action_summary,
            )
        except Exception:
            return _build_probe_response(
                mode="draft", target=target, status="failed",
                latency_ms=round((perf_counter() - started) * 1000, 1), error="SETTINGS_PROBE_FAILED",
                credential_mode=request.credential_mode, credential_actions=action_summary,
            )


def latest_probes(bundle=None, *, targets=None):
    if bundle is not None:
        return probe_store.load_evaluated_probes(bundle, targets=targets)
    return dict(_RESULTS)

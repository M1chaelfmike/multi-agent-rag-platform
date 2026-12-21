"""Persistent model catalog and deployment-authenticated operator actions.

Bootstrap shares revocable sessions through the protected DATA_DIR.
Legacy deployments keep their process-local session store.
"""
from contextlib import contextmanager
from time import time
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import os
import re
from secrets import compare_digest, token_urlsafe
from time import monotonic
from typing import Annotated
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.authentication import COOKIE, Identity, SystemAdmin, current_principal, require_super_admin
from app.services.provider_configuration import provider_operation
from app.core.config import Settings, get_settings
from app.core.config_loader import ConfigError, load_model_admin_token
from app.db.session import get_database_manager, get_db_session
from app.schemas.model_dispatch import (
    CanonicalCaptionDefaultUpdate,
    CanonicalModelDraft,
    CanonicalModelDelete,
    CanonicalModelEdit,
    CanonicalModelLifecycle,
    CanonicalModelVerify,
    CanonicalVisionRemoval,
    GlobalKnowledgeBaseDefaultUpdate,
    GlobalSingleDefaultUpdate,
    ModelDefault,
    ModelDraft,
    ModelPatch,
    ModelProbe,
    ModelVerify,
    Purpose,
)
from app.services import default_models, model_directory as directory
from app.services.model_capability_projection import project_registry
from app.services import canonical_model_management, canonical_model_deletion
from app.services.model_availability import (
    ModelDisableImpactChangedError,
    ModelUnavailableError,
    provider_binding_diagnostics,
)
from app.services.model_registry import ModelError, describe_providers, provider_model


ADMIN_SESSION_COOKIE = "cdp_model_admin_session"
ADMIN_SESSION_TTL_SECONDS = 8 * 3600
ADMIN_SESSION_IDLE_TTL_SECONDS = 2 * 3600
_MAX_ADMIN_SESSIONS = 128
ADMIN_LOGIN_MAX_FAILURES = 5
ADMIN_LOGIN_WINDOW_SECONDS = 60.0
_MAX_LOGIN_BUCKETS = 256
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


@dataclass
class _AdminSessionEntry:
    actor: str
    expires_at: float
    idle_expires_at: float
    token_digest: str


# In-process opaque session ID -> _AdminSessionEntry (single-worker FastAPI only).
_ADMIN_SESSIONS: dict[str, _AdminSessionEntry] = {}
# Bounded per-client sliding window of failed login timestamps (monotonic seconds).
_ADMIN_LOGIN_FAILURES: dict[str, deque[float]] = {}


class AdminSessionLogin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=512)


class ManagementRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request):
            headers = {"Cache-Control": "no-store"}
            try:
                response = await handler(request)
                response.headers.update(headers)
                return response
            except RequestValidationError as exc:
                raise HTTPException(422, [{"loc": error["loc"], "type": error["type"]}
                                         for error in exc.errors()], headers=headers) from None
            except (ModelUnavailableError, ModelDisableImpactChangedError) as exc:
                raise HTTPException(exc.status, exc.to_detail(), headers=headers) from None
            except directory.DirectoryError as exc:
                raise HTTPException(exc.status, str(exc), headers=headers) from None
            except ModelError as exc:
                raise HTTPException(422, str(exc), headers=headers) from None
            except HTTPException as exc:
                exc.headers = {**(exc.headers or {}), **headers}
                raise

        return handle


router = APIRouter(tags=["Model registry"], route_class=ManagementRoute)
BootstrapSettings = Annotated[Settings, Depends(get_settings)]


async def management_settings(actor: SystemAdmin):
    # Resolve runtime bindings after authorization, including on direct requests.
    async with provider_operation() as settings:
        yield settings


Config = Annotated[Settings, Depends(management_settings)]


def _configured_model_admin() -> tuple[str, str] | None:
    actor = os.environ.get("CDP_MODEL_ADMIN_ID", "")
    if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,80}", actor):
        return None
    try:
        token = load_model_admin_token().get_secret_value()
    except ConfigError:
        return None
    if not re.fullmatch(r"[!-~]{32,512}", token):
        return None
    return actor, token


@contextmanager
def _session_store():
    from app.db.bootstrap_runtime import bootstrap_store
    from app.db.bootstrap_store import BootstrapError

    store = bootstrap_store()
    if not store.managed:
        yield _ADMIN_SESSIONS, monotonic(), lambda sid: sid
        return
    try:
        with store.admin_sessions() as data:
            sessions = {key: _AdminSessionEntry(**value) for key, value in data.items()}
            yield sessions, time(), _token_digest
            data.clear()
            data.update({key: vars(entry) for key, entry in sessions.items()})
    except (OSError, BootstrapError, ValueError, TypeError, AttributeError):
        raise HTTPException(503, "ADMIN_SESSION_STORE_UNAVAILABLE") from None


def _prune_admin_sessions(now: float, sessions) -> None:
    expired = [
        sid for sid, entry in sessions.items()
        if entry.expires_at <= now or entry.idle_expires_at <= now
    ]
    for sid in expired:
        sessions.pop(sid, None)


def _token_digest(token: str) -> str:
    return sha256(token.encode("utf-8")).hexdigest()


def _allowed_console_origins(settings: Settings) -> set[str]:
    configured = urlsplit(settings.ASSET_BASE_URL)
    allowed = {f"{configured.scheme}://{configured.netloc}"}
    if configured.hostname in {"127.0.0.1", "localhost"}:
        port = f":{configured.port}" if configured.port else ""
        allowed.update({f"{configured.scheme}://{host}{port}" for host in ("127.0.0.1", "localhost")})
    return allowed


def _require_admin_cookie_origin(request: Request, settings: Settings, *, require_present: bool) -> None:
    """Enforce same-origin browser context for cookie-authenticated endpoints.

    Checks `Sec-Fetch-Site` (when present), `Origin`, and `Referer` fallback so
    cross-site or missing-origin browser write requests fail closed without
    affecting `Authorization: Bearer` API/CLI callers.
    """
    fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
    if fetch_site and fetch_site not in {"same-origin", "none"}:
        raise HTTPException(403, "CONSOLE_ORIGIN_NOT_ALLOWED")

    allowed = _allowed_console_origins(settings)
    origin = request.headers.get("origin")
    if origin is not None:
        if origin not in allowed:
            raise HTTPException(403, "CONSOLE_ORIGIN_NOT_ALLOWED")
        return

    referer = request.headers.get("referer")
    if referer is not None:
        parsed = urlsplit(referer)
        referer_origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
        if referer_origin not in allowed:
            raise HTTPException(403, "CONSOLE_ORIGIN_NOT_ALLOWED")
        return

    if require_present and fetch_site != "same-origin":
        raise HTTPException(403, "CONSOLE_ORIGIN_REQUIRED")


def _session_cookie_secure(request: Request, settings: Settings) -> bool:
    """Derive Cookie Secure flag from request transport or configured public URL only.

    Never trusts raw `X-Forwarded-Proto` from unverified client headers.
    """
    return request.url.scheme == "https" or urlsplit(settings.ASSET_BASE_URL).scheme == "https"


def _login_rate_key(request: Request) -> str:
    host = request.client.host if request.client and request.client.host else "unknown"
    return host[:64]


def _check_login_rate_limit(key: str, now: float) -> None:
    cutoff = now - ADMIN_LOGIN_WINDOW_SECONDS
    for bucket_key in list(_ADMIN_LOGIN_FAILURES):
        bucket = _ADMIN_LOGIN_FAILURES[bucket_key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            _ADMIN_LOGIN_FAILURES.pop(bucket_key, None)
    bucket = _ADMIN_LOGIN_FAILURES.get(key)
    if bucket and len(bucket) >= ADMIN_LOGIN_MAX_FAILURES:
        retry_after = max(1, int(ADMIN_LOGIN_WINDOW_SECONDS - (now - bucket[0])) + 1)
        raise HTTPException(
            429,
            "MODEL_ADMIN_RATE_LIMITED",
            headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
        )


def _record_login_failure(key: str, now: float) -> None:
    if key not in _ADMIN_LOGIN_FAILURES:
        while len(_ADMIN_LOGIN_FAILURES) >= _MAX_LOGIN_BUCKETS:
            oldest = next(iter(_ADMIN_LOGIN_FAILURES))
            _ADMIN_LOGIN_FAILURES.pop(oldest, None)
        _ADMIN_LOGIN_FAILURES[key] = deque()
    _ADMIN_LOGIN_FAILURES[key].append(now)


# Existing management routers and dependency overrides use these aliases.
require_model_admin = require_super_admin
Admin = SystemAdmin


def _bootstrap_open() -> bool:
    from app.db.bootstrap_runtime import bootstrap_store
    from app.db.bootstrap_store import BootstrapError

    store = bootstrap_store()
    try:
        return store.managed and store.load() is None and not store.initializing()
    except (BootstrapError, OSError):
        return False


def _require_bootstrap_credentials() -> tuple[str, str]:
    if not _bootstrap_open():
        _ADMIN_SESSIONS.clear()
        raise HTTPException(403, "BOOTSTRAP_OPERATOR_DISABLED", headers={"Cache-Control": "no-store"})
    configured = _configured_model_admin()
    if configured is None:
        # First-run sessions are shared by processes through the bootstrap store.
        with _session_store() as (sessions, _, _):
            sessions.clear()
        raise HTTPException(403, "BOOTSTRAP_OPERATOR_DISABLED", headers={"Cache-Control": "no-store"})
    return configured


def _authenticate_bootstrap_operator(request: Request) -> tuple[str, str]:
    """Machine-only credential for first-run database setup; never a human administrator."""
    actor, token = _require_bootstrap_credentials()
    authorization = request.headers.get("authorization", "")
    if authorization:
        scheme, _, supplied = authorization.partition(" ")
        if scheme.lower() != "bearer" or not compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(401, "BOOTSTRAP_AUTH_REQUIRED", headers={"WWW-Authenticate": "Bearer"})
        return actor, "bearer"
    session_id = request.cookies.get(ADMIN_SESSION_COOKIE, "")
    if session_id:
        with _session_store() as (sessions, now, identity):
            _prune_admin_sessions(now, sessions)
            entry = sessions.get(identity(session_id))
            if entry and entry.actor == actor and compare_digest(entry.token_digest, _token_digest(token)):
                _require_admin_cookie_origin(
                    request, get_settings(), require_present=request.method.upper() in _UNSAFE_METHODS
                )
                entry.idle_expires_at = min(entry.expires_at, now + ADMIN_SESSION_IDLE_TTL_SECONDS)
                return entry.actor, "session"
            sessions.pop(identity(session_id), None)
    raise HTTPException(401, "BOOTSTRAP_AUTH_REQUIRED", headers={"WWW-Authenticate": "Bearer"})


def require_bootstrap_operator(request: Request) -> str:
    actor, _ = _authenticate_bootstrap_operator(request)
    return actor


BootstrapOperator = Annotated[str, Depends(require_bootstrap_operator)]


@router.get("/models/admin/session")
async def get_admin_session(
    request: Request,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    # First-run machine sessions must work before a database manager exists.
    actor = None
    if request.cookies.get(COOKIE) and not _bootstrap_open():
        async with get_database_manager().session_factory() as db:
            try:
                actor = await current_principal(request, db)
            except HTTPException:
                pass
    if actor is not None and actor.role == "SUPER_ADMIN":
        return {
            "configured": True,
            "authenticated": True,
            "actor": actor.employee_id,
            "auth_mode": "identity",
        }
    try:
        bootstrap_actor, mode = _authenticate_bootstrap_operator(request)
    except HTTPException:
        bootstrap_actor, mode = None, None
    return {
        "configured": True,
        "authenticated": bootstrap_actor is not None,
        "actor": bootstrap_actor,
        "auth_mode": mode,
    }


@router.post("/models/admin/session")
def create_admin_session(payload: AdminSessionLogin, request: Request, response: Response, settings: BootstrapSettings):
    response.headers["Cache-Control"] = "no-store"
    _require_admin_cookie_origin(request, settings, require_present=True)
    actor, token = _require_bootstrap_credentials()
    now = monotonic()
    rate_key = _login_rate_key(request)
    _check_login_rate_limit(rate_key, now)
    if not compare_digest(payload.token.encode(), token.encode()):
        _record_login_failure(rate_key, now)
        raise HTTPException(401, "BOOTSTRAP_AUTH_REQUIRED", headers={"WWW-Authenticate": "Bearer"})
    _ADMIN_LOGIN_FAILURES.pop(rate_key, None)
    session_id = token_urlsafe(32)
    with _session_store() as (sessions, now, identity):
        _prune_admin_sessions(now, sessions)
        previous_sid = request.cookies.get(ADMIN_SESSION_COOKIE, "")
        sessions.pop(identity(previous_sid), None)
        while len(sessions) >= _MAX_ADMIN_SESSIONS:
            sessions.pop(next(iter(sessions)))
        sessions[identity(session_id)] = _AdminSessionEntry(
            actor=actor,
            expires_at=now + ADMIN_SESSION_TTL_SECONDS,
            idle_expires_at=now + ADMIN_SESSION_IDLE_TTL_SECONDS,
            token_digest=_token_digest(token),
        )
    response.set_cookie(
        key=ADMIN_SESSION_COOKIE,
        value=session_id,
        max_age=ADMIN_SESSION_TTL_SECONDS,
        httponly=True,
        samesite="strict",
        secure=_session_cookie_secure(request, settings),
        path="/api/v1",
    )
    return {"configured": True, "authenticated": True, "actor": actor, "auth_mode": "session"}


@router.delete("/models/admin/session")
def delete_admin_session(request: Request, response: Response, settings: BootstrapSettings):
    response.headers["Cache-Control"] = "no-store"
    _require_admin_cookie_origin(request, settings, require_present=True)
    session_id = request.cookies.get(ADMIN_SESSION_COOKIE)
    if session_id and _bootstrap_open():
        with _session_store() as (sessions, _, identity):
            sessions.pop(identity(session_id), None)
    response.delete_cookie(
        key=ADMIN_SESSION_COOKIE,
        path="/api/v1",
        httponly=True,
        samesite="strict",
        secure=_session_cookie_secure(request, settings),
    )
    return {
        "configured": True,
        "authenticated": False,
        "actor": None,
        "auth_mode": None,
    }


@router.get("/providers")
async def providers(settings: Config, actor: Admin):
    diagnostics = None
    try:
        async with get_database_manager().engine.connect() as conn:
            diagnostics = await provider_binding_diagnostics(conn, settings)
    except Exception:
        diagnostics = None
    values = []
    for provider, item in describe_providers(settings).items():
        if diagnostics is not None and provider in diagnostics:
            values.append({**item, **diagnostics[provider]})
            continue
        readiness = {}
        errors = []
        for purpose in item["capabilities"]:
            try:
                provider_model(settings, provider, purpose, "")
            except ModelError as exc:
                err = str(exc)
                readiness[purpose] = err
                if err not in errors:
                    errors.append(err)
            else:
                readiness[purpose] = "configured"
        values.append({
            **item,
            "capability_status": readiness,
            "available": bool(item["enabled"]) and not errors,
            "errors": errors,
            "registered_models_count": 0,
            "bound_knowledge_bases_count": 0,
            "affected_models": [],
        })
    return {"providers": values}


@router.get("/models/choices")
async def model_choices(actor: Identity, db: Annotated[AsyncSession, Depends(get_db_session)]):
    async with provider_operation() as settings:
        return {"models": await directory.business_choices(db, settings)}


@router.get("/models")
async def models(settings: Config, actor: SystemAdmin, purpose: Purpose | None = None,
                 provider: Annotated[str | None, Query(max_length=64)] = None, include_hidden: bool = False):
    async with get_database_manager().engine.connect() as conn:
        return {"models": await directory.list_models(conn, settings, provider, purpose,
                                                      include_hidden=include_hidden)}


@router.post("/models", status_code=201)
async def create_model(payload: ModelDraft, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.register_legacy(conn, settings, actor, payload)


@router.post("/models/probe")
async def legacy_probe(payload: ModelProbe, settings: Config, actor: Admin,
                       request_id: Annotated[UUID, Header(alias="Idempotency-Key")]):
    db = get_database_manager()
    async with db.engine.connect() as conn:
        await directory.require_registry(conn)
        row = await directory.find_model(conn, payload.provider, payload.purpose, payload.model)
        if row is None:
            raise directory.DirectoryError("MODEL_NOT_FOUND", 404)
    result = await directory.verify(db, settings, row["id"], actor, request_id, legacy_management=True)
    status = result["attempt"]["status"]
    return {**result["model"], "request_id": request_id, "status": status if status == "verified" else "unavailable",
            "error": result["attempt"]["error"]}


@router.get("/models/defaults")
async def get_global_defaults(settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        return await default_models.read_global_defaults(conn, settings)


@router.put("/models/defaults/chat")
async def update_chat_default(payload: GlobalSingleDefaultUpdate, response: Response, settings: Config, actor: Admin):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        return await default_models.set_chat_default(
            conn, settings, actor, model_id=payload.model_id, row_version=payload.row_version
        )


@router.put("/models/defaults/vlm-caption")
async def update_vlm_caption_default(
    payload: CanonicalCaptionDefaultUpdate, response: Response, settings: Config, actor: Admin
):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await default_models.set_vlm_caption_default(
            conn, settings, actor, model_id=payload.model_id, row_version=payload.row_version
        )


@router.put("/models/defaults/knowledge-base")
async def update_kb_default(
    payload: GlobalKnowledgeBaseDefaultUpdate, response: Response, settings: Config, actor: Admin
):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        return await default_models.set_knowledge_base_default(
            conn,
            settings,
            actor,
            embedding_model_id=payload.embedding_model_id,
            reranker_model_id=payload.reranker_model_id,
            changed=payload.model_fields_set,
            row_version=payload.row_version,
        )


@router.get("/models/defaults/events")
async def get_global_default_events(
    response: Response, actor: Admin,
    limit: Annotated[int, Query(ge=1, le=200)] = 50
):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        return {"events": await default_models.read_default_events(conn, limit=limit)}


@router.get("/models/registry/defaults")
async def get_canonical_defaults(settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await default_models.read_canonical_defaults(conn, settings)


@router.put("/models/registry/defaults/vlm-caption")
async def update_canonical_caption_default(payload: CanonicalCaptionDefaultUpdate, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await default_models.set_canonical_caption_default(
            conn, settings, actor, model_id=payload.model_id, row_version=payload.row_version)


@router.get("/models/registry-preview")
async def registry_preview(response: Response, settings: Config, actor: Admin):
    """Read-only migration preview; existing registry API remains unchanged."""
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        await directory.require_identities(conn)
        rows = await directory.list_models(conn, settings, include_hidden=True)
    return project_registry(rows)


@router.get("/models/registry/catalog/{provider}")
async def model_catalog(provider: str, actor: SystemAdmin):
    from app.services.provider_configuration import discover_models
    return {"models": await discover_models(provider)}


@router.get("/models/registry")
async def list_canonical_models(settings: Config, actor: Admin):
    async with get_database_manager().engine.connect() as conn:
        await directory.require_registry(conn)
        return await canonical_model_management.list_registry(conn, settings)


@router.post("/models/registry", status_code=201)
async def create_canonical_model(payload: CanonicalModelDraft, settings: Config, actor: Admin):
    """Create a canonical draft and its optional Caption projection atomically."""
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.register(conn, settings, actor, payload)


@router.patch("/models/registry/{model_id}")
async def edit_canonical_model(model_id: UUID, payload: CanonicalModelEdit, settings: Config, actor: Admin):
    """Edit one canonical model; never edit a Caption projection directly."""
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.edit(conn, settings, model_id, actor, payload)


@router.get("/models/registry/{model_id}/disable-impact")
async def canonical_disable_impact(model_id: UUID, settings: Config, actor: Admin):
    async with get_database_manager().engine.connect() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.lifecycle_impact(conn, model_id)


@router.put("/models/registry/{model_id}/lifecycle")
async def set_canonical_lifecycle(model_id: UUID, payload: CanonicalModelLifecycle, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.set_lifecycle(conn, settings, model_id, actor, payload)


@router.get("/models/registry/{model_id}/delete-impact")
async def canonical_delete_impact(model_id: UUID, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_deletion.deletion_impact(conn, model_id)


@router.delete("/models/registry/{model_id}")
async def delete_canonical_model(model_id: UUID, payload: CanonicalModelDelete, settings: Config, actor: Admin):
    try:
        async with get_database_manager().engine.begin() as conn:
            await directory.require_registry(conn)
            await directory.require_identities(conn)
            return await canonical_model_deletion.delete_model(conn, model_id, actor, payload)
    except IntegrityError as exc:
        if getattr(exc.orig, "sqlstate", None) == "23503":
            raise directory.DirectoryError("MODEL_DELETE_REFERENCED", 409) from None
        raise


@router.get("/models/registry/{model_id}/vision/disable-impact")
async def canonical_vision_removal_impact(model_id: UUID, settings: Config, actor: Admin):
    async with get_database_manager().engine.connect() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.vision_removal_impact(conn, model_id)


@router.post("/models/registry/{model_id}/vision/remove")
async def canonical_remove_vision(model_id: UUID, payload: CanonicalVisionRemoval, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.remove_vision(conn, settings, model_id, actor, payload)


@router.post("/models/registry/{model_id}/verify")
async def verify_canonical_model(model_id: UUID, payload: CanonicalModelVerify, settings: Config, actor: Admin):
    """Verify exactly one capability via the original durable attempt lifecycle."""
    return await directory.verify(get_database_manager(), settings, model_id, actor, payload.request_id,
                                  canonical_capability=payload.capability)


@router.get("/models/{model_id}")
async def model_details(model_id: UUID, settings: Config, actor: Admin):
    async with get_database_manager().engine.connect() as conn:
        await directory.require_registry(conn)
        return directory.public_model(settings, await directory.get_model(conn, model_id))


@router.patch("/models/{model_id}")
async def patch_model(model_id: UUID, payload: ModelPatch, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        await directory.require_identities(conn)
        return await canonical_model_management.patch_legacy(conn, settings, model_id, actor, payload)


@router.put("/models/{model_id}/default")
async def default_model(model_id: UUID, payload: ModelDefault, settings: Config, actor: Admin):
    async with get_database_manager().engine.begin() as conn:
        await directory.require_registry(conn)
        return await directory.set_default(conn, settings, model_id, actor, value=payload.is_default,
                                           row_version=payload.row_version)


@router.post("/models/{model_id}/verify")
async def verify_model(model_id: UUID, payload: ModelVerify, settings: Config, actor: Admin):
    if payload.feature:
        return await directory.verify(get_database_manager(), settings, model_id, actor, payload.request_id, payload.feature, legacy_management=True)
    return await directory.verify(get_database_manager(), settings, model_id, actor, payload.request_id, legacy_management=True)


@router.get("/models/{model_id}/disable-impact")
async def model_disable_impact(model_id: UUID, response: Response, actor: Admin):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        await directory.require_registry(conn)
        return await directory.disable_impact(conn, model_id)


@router.get("/models/{model_id}/events")
async def model_events(model_id: UUID, response: Response, actor: Admin,
                       limit: Annotated[int, Query(ge=1, le=100)] = 50):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        await directory.require_registry(conn)
        return {"events": await directory.read_events(conn, model_id, limit)}

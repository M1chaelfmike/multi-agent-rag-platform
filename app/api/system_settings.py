import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response

from app.api.model_management import Admin, ManagementRoute
from app.core.config import get_config_bundle, get_config_summary
from app.db.session import get_database_manager
from app.services import connection_diagnostics as connections
from app.services import credential_management as creds
from app.services import config_history
from app.services import system_settings as settings_service
from app.services.model_availability import DirectoryError
from app.services.worker_config_status import compare_worker_config
from app.services.worker_runtime_status import get_worker_runtime_status

logger = logging.getLogger(__name__)
_MAX_SETTINGS_BODY_BYTES = 64 * 1024


class SettingsRoute(ManagementRoute):
    """Enforce bounded request body size before Pydantic parses credential payloads."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request):
            if request.method in {"POST", "PUT", "PATCH"}:
                content_length = request.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > _MAX_SETTINGS_BODY_BYTES:
                            raise HTTPException(
                                413, "SETTINGS_REQUEST_TOO_LARGE",
                                headers={"Cache-Control": "no-store"},
                            )
                    except ValueError:
                        pass
                body = await request.body()
                if len(body) > _MAX_SETTINGS_BODY_BYTES:
                    raise HTTPException(
                        413, "SETTINGS_REQUEST_TOO_LARGE",
                        headers={"Cache-Control": "no-store"},
                    )
            return await handler(request)

        return handle


router = APIRouter(prefix="/settings", tags=["System settings"], route_class=SettingsRoute)


@router.get("/database-status")
async def database_status(request: Request, actor: Admin):
    return await request.app.state.database_runtime.status()


@router.get("/diagnostics")
async def diagnostics(actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    bundle = get_config_bundle()
    summary = get_config_summary(role="api")
    health = await asyncio.to_thread(settings_service.configuration_health, bundle)
    identity = {"status": "unavailable"}
    worker = {"state": "unavailable"}
    try:
        db = get_database_manager()
        identity = {"status": "ok", **await connections.postgres_identity(db)}
        worker = await compare_worker_config(db, identity["revision"], summary["shared_config_digest"])
    except Exception:
        pass
    secret_statuses = [
        {
            "logical_name": spec.logical_name,
            "service": spec.service,
            "label": spec.label,
            "secret_ref": spec.secret_ref,
            "configured": spec.configured,
            "source_kind": spec.source_kind,
            "required": spec.required,
        }
        for spec in creds.describe_credentials(bundle)
    ]
    return {
        "mode": bundle.mode,
        "profile": bundle.profile,
        "schema_version": summary["schema_version"],
        "sources": bundle.sources,
        "shared_config_digest": summary["shared_config_digest"],
        "configuration_state": health["configuration_state"],
        "restart_required": health["restart_required"],
        "config_drift": health["config_drift"],
        "database": identity,
        "worker_config": worker,
        "connections": connections.latest_probes(bundle),
        "secret_statuses": secret_statuses,
        "environment_overrides": [
            key for key, source in sorted(bundle.field_sources.items())
            if source.startswith(("env:", "legacy_env:", "dotenv:"))
        ],
        "warnings": bundle.compatibility_warnings,
    }


@router.get("/worker-status")
async def worker_status(actor: Admin, response: Response):
    """Read-only Worker instance liveness and Durable task queue aggregates."""
    from app.db.bootstrap_runtime import bootstrap_store
    response.headers["Cache-Control"] = "no-store"
    bundle = get_config_bundle()
    summary = get_config_summary(role="api")
    db = get_database_manager()
    managed = bootstrap_store().managed
    revision: str | None = None
    if not managed:
        try:
            identity = await connections.postgres_identity(db)
            revision = identity.get("revision")
        except Exception:
            revision = None
    return await get_worker_runtime_status(
        db=db,
        revision=revision,
        document_jobs=managed,
        api_shared_digest=summary["shared_config_digest"],
        data_dir=getattr(bundle.settings, "DATA_DIR", None),
    )


@router.get("/audit")
async def settings_audit(
    actor: Admin,
    response: Response,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
):
    response.headers["Cache-Control"] = "no-store"
    bundle = get_config_bundle()
    data_dir = getattr(bundle.settings, "DATA_DIR", None)
    return {"items": creds.list_audit_events(data_dir=data_dir, limit=limit)}


@router.get("/history/{section}/{card}")
async def history_versions(section: settings_service.Section, card: Annotated[str, Path(max_length=64)],
                           actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return await asyncio.to_thread(config_history.list_versions, get_config_bundle(), section, card)


@router.get("/history/{section}/{card}/{version_id}")
async def history_details(section: settings_service.Section, card: Annotated[str, Path(max_length=64)],
                          version_id: Annotated[str, Path(max_length=32)], actor: Admin, response: Response,
                          revision: Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")],
                          secret_revision: Annotated[str | None, Query(pattern=r"^[a-f0-9]{64}$")] = None):
    response.headers["Cache-Control"] = "no-store"
    return await asyncio.to_thread(config_history.details, get_config_bundle(), section, card, version_id,
                                   revision, secret_revision)


@router.post("/connections/{target}/draft")
async def test_draft_connection(
    target: Annotated[str, Path(max_length=90)],
    draft: connections.DraftProbeRequest,
    actor: Admin,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    bundle = get_config_bundle()
    data_dir = getattr(bundle.settings, "DATA_DIR", None)
    try:
        result = await connections.test_draft_connection(bundle, target, draft)
    except DirectoryError as exc:
        creds.record_audit_event(
            actor=actor,
            service=target,
            operation="draft_probe",
            config_revision=draft.revision,
            success=False,
            credential_fields=sorted(draft.credentials.keys()),
            actions={k: v.action for k, v in draft.credentials.items()},
            error_code=str(exc),
            data_dir=data_dir,
        )
        raise
    creds.record_audit_event(
        actor=actor,
        service=target,
        operation="draft_probe",
        config_revision=draft.revision,
        success=result["status"] == "ok",
        credential_fields=sorted(draft.credentials.keys()),
        actions=result.get("credential_actions") or {k: v.action for k, v in draft.credentials.items()},
        error_code=result.get("error"),
        data_dir=data_dir,
    )
    return result


@router.post("/connections/{target}")
async def test_connection(target: Annotated[str, Path(max_length=90)], actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    bundle = get_config_bundle()
    result = await connections.test_connection(bundle, get_database_manager, target)
    creds.record_audit_event(
        actor=actor,
        service=target,
        operation="current_probe",
        config_revision=settings_service.settings_revision(bundle) if bundle.v4_config else "",
        success=result["status"] == "ok",
        error_code=result.get("error"),
        data_dir=getattr(bundle.settings, "DATA_DIR", None),
    )
    return result


@router.get("/{section}")
async def read_settings(section: settings_service.Section, actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    from app.db.bootstrap_runtime import bootstrap_store

    if section == "retrieval" and bootstrap_store().managed:
        raise HTTPException(409, "CONFIGURATION_USE_MANAGEMENT_API")
    bundle = get_config_bundle()
    data = await asyncio.to_thread(settings_service.read_section, bundle, section)
    summary = get_config_summary(role="api")
    worker = {"state": "unknown"}
    try:
        db = get_database_manager()
        identity = await connections.postgres_identity(db)
        worker = await compare_worker_config(db, identity["revision"], summary["shared_config_digest"])
    except Exception:
        pass
    data["worker_config"] = worker
    return data


@router.post("/{section}/preview")
async def preview_settings(
    section: settings_service.Section,
    draft: settings_service.Draft,
    actor: Admin,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    from app.db.bootstrap_runtime import bootstrap_store

    if section == "infrastructure" and bootstrap_store().managed and (
        any(key.startswith("infrastructure.database.") for key in (*draft.changes, *draft.secret_changes))
        or "database" in draft.history_restores
    ):
        raise HTTPException(409, "BOOTSTRAP_DATABASE_LOCKED")
    if bootstrap_store().managed and section in {"infrastructure", "providers", "chunking", "retrieval"}:
        raise HTTPException(409, "CONFIGURATION_USE_MANAGEMENT_API")
    bundle = get_config_bundle()
    data_dir = getattr(bundle.settings, "DATA_DIR", None)
    try:
        result = await asyncio.to_thread(settings_service.preview, bundle, section, draft)
    except DirectoryError as exc:
        creds.record_audit_event(
            actor=actor,
            service=section,
            operation="preview",
            config_revision=draft.revision,
            success=False,
            credential_fields=sorted(draft.secret_changes.keys()),
            actions={k: v.action for k, v in draft.secret_changes.items()},
            error_code=str(exc),
            apply_state="failed",
            data_dir=data_dir,
        )
        raise
    creds.record_audit_event(
        actor=actor,
        service=section,
        operation="preview",
        config_revision=draft.revision,
        success=True,
        credential_fields=sorted(draft.secret_changes.keys()),
        actions={k: v.action for k, v in draft.secret_changes.items()},
        apply_state="validated_unapplied",
        data_dir=data_dir,
    )
    return result

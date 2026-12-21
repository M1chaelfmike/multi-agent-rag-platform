"""Authenticated S2 management surface. Never accepts arbitrary configuration paths."""

import logging

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import ValidationError

from app.api.model_management import Admin, ManagementRoute
from app.schemas.dynamic_configuration import ConfigurationError, Restore, Save, definition
from app.services import processing_defaults as processing
from app.services.chunking import configuration as chunking
from app.services.dynamic_configuration import get_dynamic_configuration


PREFIX = "/settings/dynamic-config"
BODY_LIMIT = 72 * 1024
audit = logging.getLogger("app.dynamic_configuration.audit")


class ConfigurationRoute(ManagementRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request):
            try:
                return await handler(request)
            except ConfigurationError as error:
                if request.method in {"PUT", "POST"}:
                    audit.info("configuration_change_rejected method=%s config=%s actor=%s expected_revision=%s code=%s",
                               request.method, getattr(request.state, "config_id", None),
                               getattr(request.state, "actor", None), getattr(request.state, "expected_revision", None), error)
                raise HTTPException(error.status, str(error), headers={"Cache-Control": "no-store"}) from None

        return handle


router = APIRouter(prefix=PREFIX, tags=["Dynamic configuration"], route_class=ConfigurationRoute)


async def _payload(request: Request, schema):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > BODY_LIMIT:
            raise ConfigurationError("CONFIGURATION_PAYLOAD_TOO_LARGE", 413)
        body.extend(chunk)
    try:
        validated = schema.model_validate_json(body)
    except ValidationError:
        raise ConfigurationError("CONFIGURATION_INPUT_INVALID", 422) from None
    request.state.expected_revision = validated.expected_revision
    return validated


@router.get("/status")
async def status(actor: Admin):
    return await get_dynamic_configuration().readiness()


@router.post("/check-readiness")
async def check_readiness(actor: Admin):
    from app.services.business_readiness import business_readiness

    return await business_readiness()


@router.get("/{config_id}")
async def read(config_id: str, actor: Admin):
    return await get_dynamic_configuration().read(config_id)


@router.put("/{config_id}")
async def save(config_id: str, actor: Admin, request: Request):
    namespace = definition(config_id).namespace
    if namespace == "infrastructure":
        raise ConfigurationError("INFRASTRUCTURE_USE_MANAGEMENT_API", 409)
    if namespace == "provider":
        raise ConfigurationError("PROVIDER_USE_MANAGEMENT_API", 409)
    request.state.config_id, request.state.actor = config_id, actor
    service = get_dynamic_configuration()
    return await service.save(config_id, await _payload(request, Save), actor)


@router.get("/{config_id}/history")
async def history(config_id: str, actor: Admin,
                  revision: int | None = Query(None, gt=0, lt=2**63)):
    return await get_dynamic_configuration().history(config_id, revision)


@router.post("/{config_id}/restore")
async def restore(config_id: str, actor: Admin, request: Request):
    namespace = definition(config_id).namespace
    if namespace == "infrastructure":
        raise ConfigurationError("INFRASTRUCTURE_USE_MANAGEMENT_API", 409)
    if namespace == "provider":
        raise ConfigurationError("PROVIDER_USE_MANAGEMENT_API", 409)
    request.state.config_id, request.state.actor = config_id, actor
    service = get_dynamic_configuration()
    return await service.save(config_id, await _payload(request, Restore), actor)


chunking_router = APIRouter(prefix="/settings/chunking", tags=["Document chunking"],
                            route_class=ConfigurationRoute)


@chunking_router.get("")
async def chunking_read(actor: Admin):
    async with get_dynamic_configuration()._transaction() as conn:
        return chunking.management(*await chunking.load(conn))


@chunking_router.put("")
async def chunking_save(actor: Admin, command: chunking.Save):
    return await chunking.save(get_dynamic_configuration(), command, actor)


@chunking_router.get("/history")
async def chunking_history(actor: Admin):
    return await chunking.history(get_dynamic_configuration())


@chunking_router.post("/restore")
async def chunking_restore(actor: Admin, command: chunking.Restore):
    return await chunking.save(get_dynamic_configuration(), command, actor)


processing_router = APIRouter(prefix="/settings/processing-defaults", tags=["Document processing"],
                            route_class=ConfigurationRoute)


@processing_router.get("")
async def processing_read(actor: Admin):
    async with get_dynamic_configuration()._transaction() as conn:
        return processing.management(*await processing.load(conn))


@processing_router.put("")
async def processing_save(actor: Admin, command: processing.Save):
    return await processing.save(get_dynamic_configuration(), command, actor)


@processing_router.get("/history")
async def processing_history(actor: Admin):
    return await processing.history(get_dynamic_configuration())


@processing_router.post("/restore")
async def processing_restore(actor: Admin, command: processing.Restore):
    return await processing.save(get_dynamic_configuration(), command, actor)

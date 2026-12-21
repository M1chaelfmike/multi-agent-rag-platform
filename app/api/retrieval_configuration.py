"""The full retrieval configuration and history are restricted to human SAs."""
from fastapi import APIRouter, Request

from app.api.authentication import SystemAdmin
from app.api.dynamic_configuration import ConfigurationRoute, _payload
from app.services import retrieval_configuration as policy
from app.services.dynamic_configuration import get_dynamic_configuration

router = APIRouter(prefix="/settings/retrieval-defaults", tags=["Retrieval defaults"],
                   route_class=ConfigurationRoute)


@router.get("")
async def read(actor: SystemAdmin):
    async with get_dynamic_configuration()._transaction() as conn:
        revision, settings = await policy.load(conn)
        return dict(revision=revision, settings=settings)


async def _save(actor, request, schema):
    request.state.config_id, request.state.actor = policy.CONFIG_ID, actor
    command = await _payload(request, schema)
    return await policy.save(get_dynamic_configuration(), command, actor)


@router.put("")
async def save(actor: SystemAdmin, request: Request):
    return await _save(actor, request, policy.Save)


@router.get("/history")
async def history(actor: SystemAdmin):
    return await policy.history(get_dynamic_configuration())


@router.post("/restore")
async def restore(actor: SystemAdmin, request: Request):
    return await _save(actor, request, policy.Restore)

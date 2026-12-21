from fastapi import APIRouter, HTTPException, Request
from pydantic import Field

from app.api.dynamic_configuration import ConfigurationRoute, _payload
from app.api.model_management import Admin
from app.schemas.dynamic_configuration import ConfigurationError, Restore
from app.schemas.infrastructure import InfrastructureDraft
from app.services.dynamic_configuration import get_dynamic_configuration
from app.services.infrastructure_configuration import (
    StorageImpactError, draft_probe, parse_draft, probe, save_policy, service_id, verify_proof,
)


PREFIX = "/settings/infrastructure-runtime"
router = APIRouter(prefix=PREFIX, tags=["Dynamic infrastructure"], route_class=ConfigurationRoute)


@router.get("/{service}")
async def read(service: str, actor: Admin):
    info = await get_dynamic_configuration().read(service_id(service))
    if info["schema_version"] == 1 and info["settings"]:
        info["settings"]["enabled"] = False
    return info


@router.post("/{service}/test")
async def test_draft(service: str, actor: Admin, request: Request):
    service_id(service)
    draft = await _payload(request, InfrastructureDraft)
    return await draft_probe(service, draft, actor, request.app.state.database_runtime.signing_key)


@router.post("/{service}/test-current")
async def test_current(service: str, actor: Admin):
    config = await get_dynamic_configuration().resolve(service_id(service), require_enabled=False)
    if config.reference.schema_version != 2:
        raise ConfigurationError("INFRASTRUCTURE_UNVERIFIED", 409)
    return {"revision": config.reference.revision, **await probe(service, config.settings, config.credentials)}


@router.post("/{service}/initialize-resources")
async def initialize_resources(service: str, actor: Admin, request: Request):
    service_id(service)
    draft = await _payload(request, InfrastructureDraft)
    return await draft_probe(service, draft, actor, request.app.state.database_runtime.signing_key, provision=True)


@router.put("/{service}")
async def save(service: str, actor: Admin, request: Request):
    config_id = service_id(service)
    request.state.config_id, request.state.actor = config_id, actor
    draft = await _payload(request, InfrastructureDraft)
    return await _commit(service, config_id, draft, actor, request.app.state.database_runtime.signing_key)


async def _commit(service, config_id, draft, actor, signing_key):
    store = get_dynamic_configuration()
    record = parse_draft(service, draft)
    command = draft
    if isinstance(draft, RestoreInfrastructure):
        await store.restore_candidate(config_id, draft.source_revision, record)
        command = Restore(expected_revision=draft.expected_revision, credentials=draft.credentials,
                          source_revision=draft.source_revision)
    if record.enabled:
        verify_proof(signing_key, service, record, draft, actor, "ready")
        credentials = await store.draft_credentials(config_id, draft, record)
        if (await probe(service, record, credentials)).get("missing"):
            raise ConfigurationError("INFRASTRUCTURE_RESOURCE_MISSING", 409)
    try:
        return await store.save(config_id, command, actor, policy=save_policy(service, draft, actor, signing_key))
    except StorageImpactError as exc:
        raise HTTPException(409, {"code": str(exc), "affected": exc.counts}) from None


class RestoreInfrastructure(InfrastructureDraft):
    source_revision: int = Field(strict=True, gt=0, lt=2**63)


@router.post("/{service}/restore")
async def restore(service: str, actor: Admin, request: Request):
    config_id = service_id(service)
    request.state.config_id, request.state.actor = config_id, actor
    draft = await _payload(request, RestoreInfrastructure)
    return await _commit(service, config_id, draft, actor, request.app.state.database_runtime.signing_key)

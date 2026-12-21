"""Authenticated Bootstrap provider management."""

from fastapi import APIRouter, Request
from pydantic import Field

from app.api.dynamic_configuration import ConfigurationRoute, _payload
from app.api.model_management import Admin
from app.schemas.dynamic_configuration import ConfigurationError, Restore
from app.schemas.providers import PROVIDERS, DashScopeSettings, ProviderDraft, provider_config_id
from app.services.dynamic_configuration import get_dynamic_configuration
from app.services.provider_configuration import affected_bindings, parse_candidate, probe, save_policy, summarize


router = APIRouter(prefix="/settings/provider-runtime", tags=["Provider management"], route_class=ConfigurationRoute)


@router.get("")
async def providers(actor: Admin):
    return {"providers": [await summarize(provider) for provider in PROVIDERS]}


class DashScopeDraft(ProviderDraft):
    settings: DashScopeSettings


async def candidate(provider, request, actor, schema=ProviderDraft):
    request.state.config_id = provider_config_id(provider)
    request.state.actor = actor
    if provider == "dashscope":
        schema = RestoreDashScope if schema is RestoreProvider else DashScopeDraft
    draft = await _payload(request, schema)
    return draft.model_copy(update={"settings": parse_candidate(provider, draft.settings)})


@router.post("/{provider}/test")
async def test_draft(provider: str, actor: Admin, request: Request):
    draft = await candidate(provider, request, actor)
    credentials = await get_dynamic_configuration().draft_credentials(provider_config_id(provider), draft, draft.settings)
    return await probe(provider, draft.settings, credentials)


@router.post("/{provider}/test-current")
async def test_current(provider: str, actor: Admin):
    resolved = await get_dynamic_configuration().resolve(provider_config_id(provider), require_enabled=False)
    return {"revision": resolved.reference.revision, **await probe(provider, resolved.settings, resolved.credentials)}


@router.post("/{provider}/impact")
async def impact(provider: str, actor: Admin, request: Request):
    draft = await candidate(provider, request, actor)
    service = get_dynamic_configuration()
    config_id = provider_config_id(provider)
    async with service._transaction() as conn:
        current = await service.repository.record(conn, config_id)
        revision = current["revision"] if current else 0
        if revision != draft.expected_revision:
            raise ConfigurationError("CONFIGURATION_REVISION_CONFLICT", 409)
        return await affected_bindings(conn, provider, revision, current["config"] if current else {}, draft.settings)


@router.put("/{provider}")
async def save(provider: str, actor: Admin, request: Request):
    return await _commit(provider, await candidate(provider, request, actor), actor)


class RestoreProvider(ProviderDraft):
    source_revision: int = Field(strict=True, gt=0, lt=2**63)


class RestoreDashScope(RestoreProvider):
    settings: DashScopeSettings


@router.post("/{provider}/restore")
async def restore(provider: str, actor: Admin, request: Request):
    draft = await candidate(provider, request, actor, RestoreProvider)
    return await _commit(provider, draft, actor)


async def _commit(provider, draft, actor):
    config_id = provider_config_id(provider)
    service = get_dynamic_configuration()
    command = draft
    if isinstance(draft, RestoreProvider):
        await service.restore_candidate(config_id, draft.source_revision, draft.settings)
        command = Restore(expected_revision=draft.expected_revision, credentials=draft.credentials,
                          source_revision=draft.source_revision)
    if draft.settings.enabled:
        credentials = await service.draft_credentials(config_id, draft, draft.settings)
        await probe(provider, draft.settings, credentials)
    result = await service.save(config_id, command, actor, policy=save_policy(provider, draft))
    return {**result, "state": "enabled" if draft.settings.enabled else "disabled"}

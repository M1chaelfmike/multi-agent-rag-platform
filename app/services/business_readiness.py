"""On-demand checks for the default workflow. Never used as an admission gate."""
import asyncio

from app.core.config import get_config_summary, get_settings
from app.services.worker_runtime_status import load_worker_instances
from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.infrastructure import INFRA_SCHEMAS
from app.schemas.providers import PROVIDERS, provider_config_id
from app.services import infrastructure_configuration as infra, provider_configuration as providers
from app.services.default_models import read_global_defaults
from app.services.dynamic_configuration import get_dynamic_configuration


async def business_readiness():
    store = get_dynamic_configuration()
    services = {name: infra.service_id(name) for name in INFRA_SCHEMAS}
    services.update({name: provider_config_id(name) for name in PROVIDERS})
    configs = await store.resolve_many(services.values())

    async def check(name):
        config = configs[services[name]]
        if isinstance(config, ConfigurationError):
            return {"connected": False, "code": str(config)}
        revision = config.reference.revision
        try:
            if config.reference.schema_version != 2:
                raise ConfigurationError("CONFIGURATION_VERSION_UNSUPPORTED")
            probe = infra.probe if name in INFRA_SCHEMAS else providers.probe
            result = await probe(name, config.settings, config.credentials)
            if result.get("missing"):
                raise ConfigurationError("INFRASTRUCTURE_RESOURCE_MISSING")
        except ConfigurationError as exc:
            return {"revision": revision, "connected": False, "code": str(exc)}
        return {"revision": revision, "connected": True}

    checks = dict(zip(services, await asyncio.gather(*(check(name) for name in services))))
    async with providers.provider_operation() as settings, store._transaction() as conn:
        defaults = await read_global_defaults(conn, settings)
        versions = settings._managed_provider_revisions

    def available(slot):
        model = defaults[slot]
        provider = model.get("provider_id")
        return bool(model["status"] == "available" and checks.get(provider, {}).get("connected")
                    and checks[provider]["revision"] == versions.get(provider))

    digest = get_config_summary(role="api")["shared_config_digest"]
    workers = await asyncio.to_thread(load_worker_instances, get_settings().DATA_DIR, api_shared_digest=digest)
    worker = any(item["fresh"] and item["config_matched"] for item in workers)
    upload = checks["minio"]["connected"]
    parse = worker and upload and checks["mineru"]["connected"]
    return {"services": checks, "default_models": {key: defaults[key]["status"] for key in ("vlm_caption", "knowledge_base")},
            "dependencies_ready": {"worker": worker, "upload": upload, "parse": parse, "caption": parse and available("vlm_caption"),
                                   "index": worker and upload and checks["milvus"]["connected"] and available("knowledge_base"),
                                   "vector_search": checks["milvus"]["connected"] and available("knowledge_base")}}

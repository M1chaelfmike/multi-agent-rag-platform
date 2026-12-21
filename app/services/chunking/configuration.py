"""Registry-backed policy for new builds. Execution and historical reads never load policy."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.chunk_builds import Selection
from app.schemas.dynamic_configuration import ConfigurationError
from app.services.chunking.contracts import StrategyConfigError
from app.services.chunking.registry import build_default_registry
from app.services.dynamic_configuration import Repository

REGISTRY = build_default_registry()
CONFIG_ID = "infrastructure.chunking"
SCHEMA = 2
# Bound window allocations for strategies without an intrinsic upper limit.
WINDOW_LIMIT = 20_000
Revision = Annotated[int, Field(ge=0, le=2**63 - 1)]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Policy(Contract):
    enabled: bool
    params: dict[str, int]


class Settings(Contract):
    default_strategy: str
    strategies: dict[str, Policy]


class Save(Contract):
    expected_revision: Revision
    settings: Settings


class Restore(Contract):
    expected_revision: Revision
    source_revision: Revision = Field(gt=0)


def fields(info):
    return {
        name: {**spec, "minimum": spec.get("editable_minimum", spec["minimum"]),
               "maximum": spec.get("maximum", WINDOW_LIMIT)}
        for name, spec in info.config_fields.items()
        if spec["type"] == "integer" and spec.get("editable", True)
    }


def fixed(info):
    # Never accept client-selected algorithm versions or tokenizer identities.
    return {
        key: spec["default"] if "default" in spec else spec["enum"][0]
        for key, spec in info.config_fields.items()
        if spec["type"] == "string" or spec.get("editable") is False
    }


def defaults():
    return _defaults([REGISTRY.business_info()])


def legacy_defaults():
    """Historical policy fixture. Never a default for a running job."""
    return _defaults(REGISTRY.list_strategies())


def _defaults(infos):
    default = next((i.strategy_id for i in infos if i.available), None)
    if default is None:
        raise ConfigurationError("CHUNK_NO_AVAILABLE_STRATEGY")
    return Settings(default_strategy=default,
                    strategies={i.strategy_id: Policy(enabled=True, params={
                        k: f["default"] for k, f in fields(i).items()
                    }) for i in infos})


def normalize(info, params):
    specs = fields(info)
    if set(params) != set(specs) or any(
        type(v) is not int or not specs[k]["minimum"] <= v <= specs[k]["maximum"]
        for k, v in params.items()
    ):
        raise StrategyConfigError("CHUNK_PARAMETERS_INVALID")
    return REGISTRY.get(info.strategy_id, info.implementation_rev).normalize_config({**fixed(info), **params})


def validate(settings, *, saving=False, restoring=False):
    return _validate(settings, [REGISTRY.business_info()], saving=saving, restoring=restoring)


def _validate(settings, registry, *, saving=False, restoring=False):
    infos = {i.strategy_id: i for i in registry}
    if settings.strategies.keys() != infos.keys():
        raise ConfigurationError("CHUNK_REGISTRY_MISMATCH", 422)
    for sid, policy in settings.strategies.items():
        try:
            normalize(infos[sid], policy.params)
        except StrategyConfigError:
            raise ConfigurationError("CHUNK_PARAMETERS_INVALID", 422) from None
        if restoring and policy.enabled and not infos[sid].available:
            raise ConfigurationError("CHUNK_STRATEGY_UNAVAILABLE", 422)
    default = settings.default_strategy
    if default not in infos or not settings.strategies[default].enabled:
        raise ConfigurationError("CHUNK_DEFAULT_REQUIRED", 422)
    if saving and not infos[default].available:
        raise ConfigurationError("CHUNK_DEFAULT_UNAVAILABLE", 422)
    return settings


def decode(version, raw):
    if version not in (1, SCHEMA):
        raise ConfigurationError("CHUNK_CONFIGURATION_VERSION_UNSUPPORTED")
    try:
        settings = Settings.model_validate(raw)
        if version == 1:
            # Verify the full old shape before adapting. Never reinterpret chars as tokens.
            _validate(settings, REGISTRY.list_strategies())
            return defaults()
        return validate(settings)
    except (ValidationError, ConfigurationError):
        raise ConfigurationError("CHUNK_CONFIGURATION_INVALID") from None


async def load(db):
    try:
        row = await Repository.record(db, CONFIG_ID)
    except SQLAlchemyError:
        raise ConfigurationError("CHUNK_CONFIGURATION_UNAVAILABLE") from None
    if row is None:
        return 0, defaults()
    if row["namespace"] != "infrastructure":
        raise ConfigurationError("CHUNK_CONFIGURATION_INVALID")
    return row["revision"], decode(row["schema_version"], row["config"])


def candidates(settings):
    info = REGISTRY.business_info()
    _validate(settings, [info])
    return _enabled(settings, [info])


def _enabled(settings, registry):
    infos = [i for i in registry if i.available and settings.strategies[i.strategy_id].enabled]
    if not infos:
        raise ConfigurationError("CHUNK_NO_AVAILABLE_STRATEGY")
    return sorted(infos, key=lambda i: i.strategy_id != settings.default_strategy)


def accept(settings, selections=None):
    """Freeze only Native V2. Public requests cannot opt back into a legacy matrix."""
    return _freeze(settings, candidates(settings), selections)


def legacy_accept(settings, selections=None):
    """Reconstruct an old identity for compatibility tests only."""
    infos = REGISTRY.list_strategies()
    _validate(settings, infos)
    return _freeze(settings, _enabled(settings, infos), selections)


def _freeze(settings, infos, selections):
    allowed = {i.strategy_id: i for i in infos}
    if selections is None:
        selections = [Selection(strategy_id=i.strategy_id, strategy_revision=i.strategy_rev)
                      for i in allowed.values()]
    result = {}
    for item in selections:
        sid = item.strategy_id
        info = allowed.get(sid)
        if not info or sid in result or item.strategy_revision != info.strategy_rev:
            raise ConfigurationError("CHUNK_STRATEGY_INVALID", 422)
        try:
            params = normalize(info, {**settings.strategies[sid].params, **item.params})
        except StrategyConfigError:
            raise ConfigurationError("CHUNK_PARAMETERS_INVALID", 422) from None
        result[sid] = dict(strategy_revision=info.strategy_rev,
                           implementation_rev=info.implementation_rev, params=params)
    if not result:
        raise ConfigurationError("CHUNK_SELECTION_EMPTY", 422)
    return result


def execution_params(info, snapshot):
    if (not isinstance(snapshot, dict) or snapshot.get("strategy_revision") != info.strategy_rev
            or snapshot.get("implementation_rev") != info.implementation_rev
            or not isinstance(snapshot.get("params"), dict)):
        raise StrategyConfigError("CHUNK_SNAPSHOT_MISMATCH")
    params = snapshot["params"]
    normalized = normalize(info, {k: v for k, v in params.items() if k not in fixed(info)})
    if normalized != params:
        raise StrategyConfigError("CHUNK_SNAPSHOT_MISMATCH")
    return normalized


def management(revision, settings):
    return dict(revision=revision, settings=settings, registry=[
        dict(strategy_id=i.strategy_id, strategy_revision=i.strategy_rev,
             display_name=i.display_name, description=i.description,
             available=i.available, config_fields=fields(i), identity={k: v for k, v in fixed(i).items() if isinstance(v, str)},
             unavailable_reason=None if i.available else (
                 "离线 Tokenizer 缺失或校验失败" if "tokenizer" in fixed(i) else "运行依赖不可用"
             )) for i in [REGISTRY.business_info()]
    ])


async def save(service, command, actor):
    async with service._transaction(write=True) as conn:
        await service.lock_record(conn, CONFIG_ID)
        revision, before = await load(conn)
        if revision != command.expected_revision:
            raise ConfigurationError("CONFIGURATION_REVISION_CONFLICT", 409)
        source = None
        if isinstance(command, Restore):
            source = command.source_revision
            event = (await conn.execute(text("""
                SELECT schema_version,snapshot FROM dynamic_config_events
                WHERE config_id=:id AND revision=:revision
            """), dict(id=CONFIG_ID, revision=source))).mappings().one_or_none()
            if not event:
                raise ConfigurationError("CONFIGURATION_HISTORY_NOT_FOUND", 404)
            if event["schema_version"] != SCHEMA:
                # Restoring an old matrix as E4 would misrepresent the audit event.
                raise ConfigurationError("CHUNK_CONFIGURATION_VERSION_UNSUPPORTED", 422)
            settings = decode(event["schema_version"], event["snapshot"])
        else:
            settings = command.settings
        validate(settings, saving=True, restoring=source is not None)
        # Keep the actual schema-1 settings in the event diff on the first explicit save.
        previous = before.model_dump()
        if revision:
            record = await Repository.record(conn, CONFIG_ID)
            if record["schema_version"] == 1:
                previous = record["config"]
        data = settings.model_dump()
        await Repository.write_record(conn, CONFIG_ID, "infrastructure", revision + 1,
                                      data, actor, schema_version=SCHEMA)
        await Repository.write_event(conn, CONFIG_ID, revision + 1, actor, previous,
                                     data, {}, source, schema_version=SCHEMA)
        return management(revision + 1, settings)


async def history(service):
    async with service._transaction() as conn:
        rows = (await conn.execute(text("""
            SELECT revision,changed_at,actor,restored_from,changes
            FROM dynamic_config_events WHERE config_id=:id ORDER BY revision DESC LIMIT 100
        """), {"id": CONFIG_ID})).mappings()
        return [dict(row) for row in rows]

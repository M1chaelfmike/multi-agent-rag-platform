"""Versioned retrieval policy. Readers share the caller's PostgreSQL transaction."""
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.dynamic_configuration import ConfigurationError
from app.services.chunking.configuration import Contract, Restore, Revision
from app.services.dynamic_configuration import Repository


def resolve(settings, supplied):
    """Resolve only explicitly supplied overrides, including the legacy top_k."""
    from app.services.multi_implementation_retrieval import RetrievalUnavailable

    mode = supplied.get("mode", settings.default_mode)
    if mode not in settings.modes:
        raise RetrievalUnavailable("RETRIEVAL_MODE_DISABLED", "检索模式未开放", status=403)
    limits = {key: supplied.get(key, supplied.get("top_k", getattr(settings, key)))
              for key in ("dense_top_k", "lexical_top_k", "fusion_top_k")}
    cap = limits["fusion_top_k" if mode == "hybrid" else mode + "_top_k"]
    rerank = supplied.get("rerank", settings.rerank)
    threshold = supplied.get("min_rerank_score", settings.min_rerank_score)
    return dict(**limits, mode=mode, allowed_modes=tuple(settings.modes), top_k=cap, top_n=supplied.get("top_n", min(cap, settings.top_n)),
                rrf_k=supplied.get("rrf_k", settings.rrf_k), rerank=rerank,
                min_rerank_score=None if rerank is False else threshold)


CONFIG_ID = "infrastructure.retrieval"
SCHEMA = 1
Mode = Literal["dense", "lexical", "hybrid"]
Limit = Annotated[int, Field(ge=1, le=100)]


class Settings(Contract):
    default_mode: Mode
    modes: list[Mode] = Field(min_length=1, max_length=3)
    dense_top_k: Limit
    lexical_top_k: Limit
    fusion_top_k: Limit
    top_n: Limit
    rrf_k: int = Field(ge=1, le=1000)
    rerank: bool | None
    min_rerank_score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def check_defaults(self):
        if self.default_mode not in self.modes or len(self.modes) != len(set(self.modes)):
            raise ValueError("RETRIEVAL_MODES_INVALID")
        caps = {"dense": self.dense_top_k, "lexical": self.lexical_top_k, "hybrid": self.fusion_top_k}
        if any(self.top_n > caps[mode] for mode in self.modes):
            raise ValueError("RETRIEVAL_TOP_N_INVALID")
        return self


class Save(Contract):
    expected_revision: Revision
    settings: Settings


def defaults():
    return Settings(default_mode="dense", modes=["dense", "lexical", "hybrid"],
                    dense_top_k=10, lexical_top_k=10, fusion_top_k=10, top_n=10,
                    rrf_k=60, rerank=None, min_rerank_score=None)


def decode(version, raw):
    if type(version) is not int or version != SCHEMA:
        raise ConfigurationError("RETRIEVAL_CONFIGURATION_VERSION_UNSUPPORTED")
    try:
        return Settings.model_validate(raw)
    except ValidationError:
        raise ConfigurationError("RETRIEVAL_CONFIGURATION_INVALID") from None


async def load(db):
    try:
        row = await Repository.record(db, CONFIG_ID)
    except SQLAlchemyError:
        raise ConfigurationError("RETRIEVAL_CONFIGURATION_UNAVAILABLE") from None
    if row is None:
        return 0, defaults()
    if row["namespace"] != "infrastructure":
        raise ConfigurationError("RETRIEVAL_CONFIGURATION_INVALID")
    return row["revision"], decode(row["schema_version"], row["config"])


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
            settings = decode(event["schema_version"], event["snapshot"])
        else:
            settings = command.settings
        data = settings.model_dump()
        await Repository.write_record(conn, CONFIG_ID, "infrastructure", revision + 1,
                                      data, actor, schema_version=SCHEMA)
        await Repository.write_event(conn, CONFIG_ID, revision + 1, actor, before.model_dump(),
                                     data, {}, source, schema_version=SCHEMA)
        return dict(revision=revision + 1, settings=settings)


async def history(service):
    async with service._transaction() as conn:
        rows = (await conn.execute(text("""
            SELECT revision,changed_at,actor,restored_from,changes
            FROM dynamic_config_events WHERE config_id=:id ORDER BY revision DESC LIMIT 100
        """), {"id": CONFIG_ID})).mappings()
        return [dict(row) for row in rows]

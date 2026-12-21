"""API-owned defaults for newly accepted document runs."""
from typing import Literal

from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.schemas.dynamic_configuration import ConfigurationError
from app.services.chunking.configuration import Contract, Restore, Revision
from app.services.document_stages import DocumentStage, get_max_open_stage, is_stage_open, stage_index
from app.services.dynamic_configuration import Repository

CONFIG_ID = "infrastructure.processing"
SCHEMA = 1


class Settings(Contract):
    target_stage: Literal["UPLOAD", "MARKDOWN", "VLM_CAPTION", "CHUNK", "PUBLISHED"]
    analyze_images: bool


class Save(Contract):
    expected_revision: Revision
    settings: Settings


def decode(version, raw):
    if version == SCHEMA:
        try:
            return Settings.model_validate(raw)
        except ValidationError:
            pass
    raise ConfigurationError("PROCESSING_CONFIGURATION_INVALID")


def management(revision, settings):
    return dict(revision=revision, settings=settings, maximum_open_stage=get_max_open_stage().value)


def validate(settings):
    if not is_stage_open(DocumentStage(settings.target_stage)):
        raise ConfigurationError("PROCESSING_TARGET_LOCKED", 422)
    if settings.target_stage == "VLM_CAPTION" and not settings.analyze_images:
        raise ConfigurationError("PROCESSING_IMAGES_REQUIRED", 422)


async def defaults(db):
    revision, settings = await load(db)
    if not revision:
        return None
    validate(settings)
    return settings


async def public_defaults(db):
    settings = await defaults(db)
    return settings.model_dump() if settings else None


def run_target(settings, fallback, start=DocumentStage.MARKDOWN):
    if settings and settings.target_stage != "UPLOAD":
        target = DocumentStage(settings.target_stage)
        if stage_index(target) >= stage_index(start):
            return target
    return fallback


async def load(db):
    try:
        row = await Repository.record(db, CONFIG_ID)
    except SQLAlchemyError:
        raise ConfigurationError("PROCESSING_CONFIGURATION_UNAVAILABLE") from None
    if row is None:
        maximum = get_max_open_stage()
        if maximum in (DocumentStage.EMBEDDING, DocumentStage.MILVUS):
            maximum = DocumentStage.CHUNK
        return 0, Settings(target_stage=maximum.value, analyze_images=True)
    if row["namespace"] != "infrastructure":
        raise ConfigurationError("PROCESSING_CONFIGURATION_INVALID")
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
        validate(settings)
        data = settings.model_dump()
        await Repository.write_record(conn, CONFIG_ID, "infrastructure", revision + 1,
                                      data, actor, schema_version=SCHEMA)
        await Repository.write_event(conn, CONFIG_ID, revision + 1, actor, before.model_dump(),
                                     data, {}, source, schema_version=SCHEMA)
        return management(revision + 1, settings)


async def history(service):
    async with service._transaction() as conn:
        rows = (await conn.execute(text("""
            SELECT revision,changed_at,actor,restored_from,snapshot AS settings
            FROM dynamic_config_events WHERE config_id=:id ORDER BY revision DESC LIMIT 100
        """), {"id": CONFIG_ID})).mappings()
        return [dict(row) for row in rows]

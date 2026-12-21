"""Transactional configuration repository and per-operation runtime resolution."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import asyncpg
from pydantic import SecretStr, ValidationError
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import SQLAlchemyError

from app.db.bootstrap_runtime import bootstrap_store
from app.db.session import get_database_manager
from app.schemas.dynamic_configuration import (
    Clear, ConfigurationError, ConfigurationReference, Keep, Replace, Restore, Save, SettingsRecord, definition,
)
from app.services.config_history import dynamic_changes
from app.services.configuration_credentials import CredentialIdentity, decrypt, encrypt, master_key
from app.schemas.infrastructure import INFRA_SCHEMAS, INFRA_SCHEMA_VERSION
from app.schemas.providers import PROVIDER_SCHEMA_VERSION, DashScopeSettings, ProviderSettings


SCHEMA_VERSION = 1
CONFIG_LOCK_DOMAIN = 42094111
KEEP = Keep(action="KEEP")


def _json_statement(sql, *columns):
    return text(sql).bindparams(*(bindparam(column, type_=JSONB) for column in columns))


def _settings(config_id, schema_version, raw):
    schema = INFRA_SCHEMAS.get(config_id.removeprefix("infrastructure.")) if schema_version == INFRA_SCHEMA_VERSION and config_id.startswith("infrastructure.") else None
    if schema_version == PROVIDER_SCHEMA_VERSION and definition(config_id).namespace == "provider":
        schema = DashScopeSettings if config_id == "provider.dashscope" else ProviderSettings
    if schema_version != SCHEMA_VERSION and schema is None:
        raise ConfigurationError("CONFIGURATION_VERSION_UNSUPPORTED")
    try:
        record = (schema or SettingsRecord).model_validate(raw)
    except ValidationError:
        raise ConfigurationError("CONFIGURATION_INVALID") from None
    if definition(config_id).https and record.endpoint.scheme != "https":
        raise ConfigurationError("CONFIGURATION_HTTPS_REQUIRED", 422)
    return record


class Repository:
    """SQL only. The caller owns the connection and its transaction."""

    @staticmethod
    async def record(conn, config_id):
        return (await conn.execute(text("SELECT * FROM dynamic_configuration WHERE config_id=:id"),
                                   {"id": config_id})).mappings().one_or_none()

    @staticmethod
    async def credentials(conn, config_id, *, envelopes=False):
        query = ("SELECT * FROM dynamic_credentials WHERE config_id=:id" if envelopes else
                 "SELECT slot, scope FROM dynamic_credentials WHERE config_id=:id")
        return {row["slot"]: row for row in (await conn.execute(text(query), {"id": config_id})).mappings()}

    @staticmethod
    async def write_record(conn, config_id, namespace, revision, settings, actor, *, schema_version=SCHEMA_VERSION):
        await conn.execute(_json_statement("""
            INSERT INTO dynamic_configuration (config_id,namespace,schema_version,revision,config,updated_by)
            VALUES (:id,:namespace,:version,:revision,:config,:actor)
            ON CONFLICT (config_id) DO UPDATE SET schema_version=EXCLUDED.schema_version, revision=EXCLUDED.revision,
                config=EXCLUDED.config, updated_by=EXCLUDED.updated_by, updated_at=now()
        """, "config"), {"id": config_id, "namespace": namespace, "version": schema_version,
                          "revision": revision, "config": settings, "actor": actor})

    @staticmethod
    async def write_credential(conn, envelope):
        await conn.execute(text("""
            INSERT INTO dynamic_credentials (config_id,slot,credential_id,kind,scope,algorithm,key_version,key_id,nonce,ciphertext)
            VALUES (:config_id,:slot,:credential_id,:kind,:scope,:algorithm,:key_version,:key_id,:nonce,:ciphertext)
            ON CONFLICT (config_id,slot) DO UPDATE SET credential_id=EXCLUDED.credential_id, kind=EXCLUDED.kind,
                scope=EXCLUDED.scope, algorithm=EXCLUDED.algorithm, key_version=EXCLUDED.key_version,
                key_id=EXCLUDED.key_id, nonce=EXCLUDED.nonce, ciphertext=EXCLUDED.ciphertext
        """), envelope)

    @staticmethod
    async def clear_credential(conn, config_id, slot):
        await conn.execute(text("DELETE FROM dynamic_credentials WHERE config_id=:id AND slot=:slot"),
                           {"id": config_id, "slot": slot})

    @staticmethod
    async def write_event(conn, config_id, revision, actor, before, after, actions, restored_from, *, schema_version=SCHEMA_VERSION):
        await conn.execute(_json_statement("""
            INSERT INTO dynamic_config_events (config_id,revision,schema_version,actor,snapshot,changes,
                                               credential_actions,restored_from,result)
            VALUES (:id,:revision,:version,:actor,:snapshot,:changes,:actions,:source,'saved')
        """, "snapshot", "changes", "actions"),
            {"id": config_id, "revision": revision, "version": schema_version, "actor": actor,
             "snapshot": after, "changes": dynamic_changes(before, after), "actions": actions, "source": restored_from})


@dataclass(frozen=True)
class ResolvedConfiguration:
    reference: ConfigurationReference
    settings: SettingsRecord
    credentials: dict[str, SecretStr] = field(repr=False)


class DynamicConfiguration:
    def __init__(self, database, store):
        self.database = database
        self.store = store
        self.repository = Repository()

    @asynccontextmanager
    async def _transaction(self, *, write=False, timeout=8):
        try:
            async with asyncio.timeout(timeout), self.database.engine.begin() as conn:
                if write:
                    await conn.execute(text("SET LOCAL lock_timeout = '4s'"))
                else:
                    await conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
                await conn.execute(text("SET LOCAL statement_timeout = '5s'"))
                yield conn
        except (SQLAlchemyError, asyncpg.PostgresError, OSError, TimeoutError):
            raise ConfigurationError("CONFIGURATION_SAVE_FAILED" if write else "CONFIGURATION_UNAVAILABLE") from None

    def _validated(self, config_id, row):
        if row["namespace"] != definition(config_id).namespace:
            raise ConfigurationError("CONFIGURATION_INVALID")
        return _settings(config_id, row["schema_version"], row["config"])

    def _summary(self, config_id, row, slots):
        spec = definition(config_id)
        return {"config_id": config_id, "namespace": spec.namespace, "schema_version": row["schema_version"] if row else SCHEMA_VERSION,
                "revision": row["revision"] if row else 0,
                "settings": self._validated(config_id, row).model_dump(mode="json") if row else None,
                "updated_at": row["updated_at"] if row else None, "updated_by": row["updated_by"] if row else None,
                "credentials": {slot: "configured" if slot in slots else "unset" for slot, _ in spec.slots}}

    async def read(self, config_id):
        definition(config_id)
        async with self._transaction() as conn:
            await master_key(conn, self.store)
            row = await self.repository.record(conn, config_id)
            return self._summary(config_id, row, await self.repository.credentials(conn, config_id))

    async def readiness(self):
        # Policies have independent schemas and management routes. Validate the
        # same snapshot without exposing them via the provider/infra API.
        from app.services import processing_defaults, retrieval_configuration
        from app.services.chunking import configuration as chunking

        policies = {module.CONFIG_ID: module for module in
                    (chunking, processing_defaults, retrieval_configuration)}
        async with self._transaction() as conn:
            key = await master_key(conn, self.store)
            rows = (await conn.execute(text("SELECT * FROM dynamic_configuration ORDER BY config_id"))).mappings()
            versions = {}
            for row in rows:
                policy = policies.get(row["config_id"])
                if policy is None:
                    self._validated(row["config_id"], row)
                else:
                    if row["namespace"] != "infrastructure":
                        raise ConfigurationError("CONFIGURATION_INVALID")
                    policy.decode(row["schema_version"], row["config"])
                versions[row["config_id"]] = row["revision"]
            if versions and key is None:
                raise ConfigurationError("CREDENTIAL_MASTER_KEY_UNBOUND")
            return {"state": "KEY_READY" if key is not None else "KEY_UNINITIALIZED", "revisions": versions}

    async def resolve(self, config_id, *, require_enabled=True) -> ResolvedConfiguration:
        definition(config_id)
        async with self._transaction() as conn:
            return await self._resolve(conn, config_id, require_enabled=require_enabled)

    async def resolve_many(self, config_ids, *, db=None):
        """Read all effective records in one PostgreSQL snapshot, with individual failures."""
        # Only reuse our own application connection. Worker sessions are bound
        # to a different engine and must never read credential envelopes.
        bind = getattr(db, "bind", None) or getattr(db, "engine", None)
        if bind is self.database.engine and db.in_transaction():
            return await self._resolve_in_transaction(db, tuple(config_ids))
        results = {}
        async with self._transaction() as conn:
            for config_id in config_ids:
                try:
                    results[config_id] = await self._resolve(conn, config_id, require_enabled=True)
                except ConfigurationError as exc:
                    results[config_id] = exc
        return results

    async def _resolve_in_transaction(self, db, ids):
        # READ COMMITTED gives one snapshot per statement. Fetch revisions and
        # their encrypted slots together without changing the caller's isolation.
        rows = (await db.execute(text("""
            SELECT c.config_id,c.namespace,c.schema_version,c.revision,c.config,
                   e.slot,e.credential_id,e.kind,e.scope,e.algorithm,e.key_version,
                   e.key_id,e.nonce,e.ciphertext
              FROM dynamic_configuration c LEFT JOIN dynamic_credentials e USING (config_id)
             WHERE c.config_id = ANY(CAST(:ids AS text[]))
        """), {"ids": list(ids)})).mappings().all()
        records, credentials = {}, {}
        for row in rows:
            cid = row["config_id"]
            records[cid] = row
            if row["slot"] is not None:
                credentials.setdefault(cid, {})[row["slot"]] = row
        results = {}
        for cid in ids:
            try:
                results[cid] = await self._resolve(
                    db, cid, require_enabled=True, snapshot=(records.get(cid), credentials.get(cid, {})),
                )
            except ConfigurationError as exc:
                results[cid] = exc
        return results

    async def _resolve(self, conn, config_id, *, require_enabled, snapshot=None):
        spec = definition(config_id)
        row = snapshot[0] if snapshot else await self.repository.record(conn, config_id)
        if row is None:
            raise ConfigurationError("CONFIGURATION_UNSET", 404)
        record = self._validated(config_id, row)
        if require_enabled and not record.enabled:
            raise ConfigurationError("CONFIGURATION_DISABLED", 409)
        key = await master_key(conn, self.store)
        if key is None:
            raise ConfigurationError("CREDENTIAL_MASTER_KEY_UNBOUND")
        envelopes = snapshot[1] if snapshot else await self.repository.credentials(conn, config_id, envelopes=True)
        if not spec.required.issubset(envelopes):
            raise ConfigurationError("CONFIGURATION_CREDENTIAL_UNSET", 409)
        credentials = {slot: decrypt(key, CredentialIdentity(config_id, slot, kind, str(record.endpoint)), envelopes[slot])
                       for slot, kind in spec.slots if slot in envelopes}
        reference = ConfigurationReference(config_id=config_id, schema_version=row["schema_version"], revision=row["revision"])
        return ResolvedConfiguration(reference, record, credentials)

    @staticmethod
    def _check_slots(config_id, command):
        spec = definition(config_id)
        if set(command.credentials) - dict(spec.slots).keys():
            raise ConfigurationError("CONFIGURATION_CREDENTIAL_SLOT_UNKNOWN", 422)
        return spec

    @staticmethod
    async def lock_record(conn, config_id):
        await conn.execute(text("SELECT pg_advisory_xact_lock(:domain,hashtext(:id))"),
                           {"domain": CONFIG_LOCK_DOMAIN, "id": config_id})

    async def save(self, config_id, command: Save | Restore, actor: str, *, policy=None):
        spec = self._check_slots(config_id, command)
        async with self._transaction(write=True) as conn:
            await self.lock_record(conn, config_id)
            row = await self.repository.record(conn, config_id)
            if (row["revision"] if row else 0) != command.expected_revision:
                raise ConfigurationError("CONFIGURATION_REVISION_CONFLICT", 409)
            before = self._validated(config_id, row).model_dump(mode="json") if row else {}
            source = command.source_revision if isinstance(command, Restore) else None
            if source is not None:
                history = (await conn.execute(text("""
                    SELECT schema_version,snapshot FROM dynamic_config_events WHERE config_id=:id AND revision=:source
                """), {"id": config_id, "source": source})).mappings().one_or_none()
                if history is None:
                    raise ConfigurationError("CONFIGURATION_HISTORY_NOT_FOUND", 404)
                schema_version = history["schema_version"]
                settings = _settings(config_id, schema_version, history["snapshot"])
            else:
                schema_version = SCHEMA_VERSION
                if policy is not None:
                    schema_version = PROVIDER_SCHEMA_VERSION if spec.namespace == "provider" else INFRA_SCHEMA_VERSION
                settings = _settings(config_id, schema_version, command.settings)
            if policy is not None:
                await policy(conn, settings, before, row["schema_version"] if row else None)

            current = await self.repository.credentials(conn, config_id)
            scope = str(settings.endpoint)
            actions = {slot: command.credentials.get(slot, KEEP) for slot, _ in spec.slots}
            retained = {slot for slot, action in actions.items() if isinstance(action, Keep) and slot in current}
            if any(current[slot]["scope"] != scope for slot in retained):
                raise ConfigurationError("CONFIGURATION_CREDENTIAL_SCOPE_CHANGED", 409)
            resulting = retained | {slot for slot, action in actions.items() if isinstance(action, Replace)}
            if resulting and spec.required and not spec.required.issubset(resulting):
                raise ConfigurationError("CONFIGURATION_CREDENTIAL_SET_INCOMPLETE", 422)

            key = await master_key(conn, self.store, initialize=True)
            next_revision = command.expected_revision + 1
            after = settings.model_dump(mode="json")
            await self.repository.write_record(conn, config_id, spec.namespace, next_revision, after, actor, schema_version=schema_version)
            for slot, kind in spec.slots:
                action = actions[slot]
                if isinstance(action, Replace):
                    await self.repository.write_credential(conn, encrypt(key, CredentialIdentity(config_id, slot, kind, scope), action.value))
                elif isinstance(action, Clear):
                    await self.repository.clear_credential(conn, config_id, slot)
            await self.repository.write_event(conn, config_id, next_revision, actor, before, after,
                                              {slot: action.action for slot, action in actions.items()}, source, schema_version=schema_version)
            return self._summary(config_id, await self.repository.record(conn, config_id), resulting)

    async def draft_credentials(self, config_id, command, settings):
        async with self._transaction() as conn:
            return await self.credentials_for_draft(conn, config_id, command, settings)

    async def credentials_for_draft(self, conn, config_id, command, settings):
        spec = self._check_slots(config_id, command)
        current = await self.repository.record(conn, config_id)
        if (current["revision"] if current else 0) != command.expected_revision:
            raise ConfigurationError("CONFIGURATION_REVISION_CONFLICT", 409)
        rows = await self.repository.credentials(conn, config_id, envelopes=True)
        result = {}
        key = await master_key(conn, self.store)
        for slot, kind in spec.slots:
            action = command.credentials.get(slot, KEEP)
            if isinstance(action, Replace):
                result[slot] = action.value
            elif isinstance(action, Keep) and slot in rows:
                scope = str(settings.endpoint)
                if rows[slot]["scope"] != scope:
                    raise ConfigurationError("CONFIGURATION_CREDENTIAL_SCOPE_CHANGED", 409)
                if key is None:
                    raise ConfigurationError("CREDENTIAL_MASTER_KEY_UNBOUND")
                result[slot] = decrypt(key, CredentialIdentity(config_id, slot, kind, scope), rows[slot])
        if not spec.required.issubset(result):
            raise ConfigurationError("CONFIGURATION_CREDENTIAL_UNSET", 422)
        return result

    async def restore_candidate(self, config_id, revision, candidate):
        events = await self.history(config_id, revision)
        if not events:
            raise ConfigurationError("CONFIGURATION_HISTORY_NOT_FOUND", 404)
        event = events[0]
        if event["schema_version"] != 2 or event["settings"] != candidate.model_dump(mode="json"):
            raise ConfigurationError("CONFIGURATION_HISTORY_MISMATCH", 409)

    async def history(self, config_id, revision=None):
        spec = definition(config_id)
        async with self._transaction() as conn:
            records = (await conn.execute(text("""
                SELECT e.revision,e.schema_version,e.changed_at,e.actor,e.snapshot,e.credential_actions,e.restored_from,e.result,
                       p.schema_version AS previous_version,p.snapshot AS previous_snapshot
                FROM dynamic_config_events e LEFT JOIN dynamic_config_events p ON p.config_id=e.config_id AND p.revision=e.revision-1
                WHERE e.config_id=:id AND (CAST(:revision AS bigint) IS NULL OR e.revision=:revision)
                ORDER BY e.revision DESC LIMIT 100
            """), {"id": config_id, "revision": revision})).mappings()
            events = []
            for row in records:
                snapshot = _settings(config_id, row["schema_version"], row["snapshot"]).model_dump(mode="json")
                previous = _settings(config_id, row["previous_version"], row["previous_snapshot"]).model_dump(mode="json") if row["previous_snapshot"] else {}
                actions = {slot: row["credential_actions"][slot] for slot, _ in spec.slots
                           if row["credential_actions"].get(slot) in {"KEEP", "REPLACE", "CLEAR"}}
                events.append({**{key: row[key] for key in ("revision", "schema_version", "changed_at", "actor", "restored_from", "result")},
                               "settings": snapshot, "changes": dynamic_changes(previous, snapshot), "credential_actions": actions})
            return events


def get_dynamic_configuration() -> DynamicConfiguration:
    store = bootstrap_store()
    if not store.managed:
        raise ConfigurationError("CONFIGURATION_SOURCE_DEPLOYMENT", 409)
    return DynamicConfiguration(get_database_manager(), store)

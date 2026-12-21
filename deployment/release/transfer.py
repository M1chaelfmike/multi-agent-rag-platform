"""One-shot, authenticated CDP configuration transfer. Run inside the API image.

Mount the endpoint's own bootstrap volume. Never mount the other endpoint's volume.
Generate a fresh key per transfer in a restricted, separate location. Only the
encrypted bundle and that key cross the boundary. The target supplies storage.json.
Run inspect before and after, remove the temporary mounts and destroy the key.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import stat
import sys

from Crypto.Cipher import AES
from pydantic import SecretStr
from sqlalchemy import text

from app.core.config import get_settings
from app.db import bootstrap_postgres as pg
from app.db.bootstrap_runtime import bootstrap_store
from app.db.bootstrap_store import V5_APP, V5_DB
from app.db.session import get_database_manager
from app.schemas.dynamic_configuration import DEFINITIONS, Replace, definition
from app.schemas.model_dispatch import ModelMetadata
from app.schemas.providers import PROVIDERS, provider_config_id
from app.services import default_models, model_directory, node_model_profiles, provider_configuration
from app.services import processing_defaults, retrieval_configuration
from app.services.chunking import configuration as chunking
from app.services.configuration_credentials import CredentialIdentity, decrypt, encrypt, master_key
from app.services.dynamic_configuration import DynamicConfiguration, Repository, _settings
from app.services.infrastructure_clients import authorize, owned_resources


REVISION = "20261220_0045"
ACTOR = "system:configuration-transfer"
FORMAT = b"cdp.v5.configuration.0043.v1"
ENVIRONMENTS = {"cdp_v5_prod": "cdp_prod", "cdp_v5_dev": "cdp_dev"}
PROVIDERS_BY_ID = {provider_config_id(name): name for name in PROVIDERS}
STORAGE = {
    "infrastructure.minio": {"endpoint", "originals_bucket", "artifacts_bucket", "assets_bucket",
                             "access_key", "secret_key"},
    "infrastructure.milvus": {"endpoint", "database", "token"},
}
POLICIES = {m.CONFIG_ID: m for m in (chunking, processing_defaults, retrieval_configuration)}
IDENTITY = "id provider_id api_model_name display_name enabled visible row_version"
MODEL = (IDENTITY + " identity_id capability origin is_default verification_status verified_at "
         "verified_policy semantic_conflict model_metadata legacy_dimensions")
PROFILE = ("id graph_key graph_version profile_key binding_key node_key profile_name model_id identity_id "
           "capability default_provider_id required_features generation_options lifecycle row_version config_version")
SLOTS = {
    "chat": ("chat_model_id", "chat_provider_id", "chat_explicit"),
    "vlm_caption": ("vlm_caption_model_id", "vlm_caption_provider_id", "vlm_caption_explicit"),
    "embedding": ("kb_embedding_model_id", "kb_provider_id", "kb_explicit"),
    "reranker": ("kb_reranker_model_id", "kb_reranker_provider_id", "kb_reranker_explicit"),
}
DEFAULT = " ".join(key for keys in SLOTS.values() for key in keys) + " row_version"
TABLES = {"model_identities": IDENTITY, "model_registry": MODEL, "agent_node_model_profiles": PROFILE}
LIMIT = 8 * 1024 * 1024


class Rejected(Exception):
    """Only literal public error codes may escape the transfer process."""


def require(ok, code):
    if not ok:
        raise Rejected(code)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "DUPLICATE_FIELD")
    return result


def read(path, limit=LIMIT):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
        require(stat.S_ISREG(os.fstat(file.fileno()).st_mode), "FILE_REQUIRED")
        data = file.read(limit + 1)
        require(0 < len(data) <= limit, "INVALID_FILE_SIZE")
        return data


def create(path, data):
    require(len(data) <= LIMIT, "TRANSFER_TOO_LARGE")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def seal(key, data):
    nonce = os.urandom(12)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    cipher.update(FORMAT)
    payload, tag = cipher.encrypt_and_digest(encode(data))
    return nonce + tag + payload


def unseal(key, data):
    try:
        cipher = AES.new(key, AES.MODE_GCM, nonce=data[:12])
        cipher.update(FORMAT)
        return json.loads(cipher.decrypt_and_verify(data[28:], data[12:28]), object_pairs_hook=unique)
    except (TypeError, ValueError):
        raise Rejected("TRANSFER_AUTHENTICATION_FAILED") from None


def binding(key, value):
    return hmac.digest(key, b"cdp.storage-isolation.v1\x00" + value.encode(), hashlib.sha256).hex()


async def rows(db, table, fields, where=""):
    # Identifiers are module constants, never bundle fields.
    sql = f"SELECT {','.join(fields.split())} FROM {table} {where}"
    return [dict(row) for row in (await db.execute(text(sql))).mappings()]


def check_policy(config_id, version, raw):
    module = POLICIES[config_id]
    settings = module.decode(version, raw)
    if module is chunking:
        chunking.validate(settings, saving=True)
    elif module is processing_defaults:
        processing_defaults.validate(settings)
    return settings.model_dump(mode="json")


async def snapshot(db, store, source, key, share=False, *, inspect_only=False):
    """Read committed configuration and its authenticated envelopes in one snapshot."""
    require(source in ENVIRONMENTS, "SOURCE_INVALID")
    require(not share or source == "cdp_v5_prod", "SHARING_DIRECTION_INVALID")
    origin = await master_key(db, store)
    require(origin is not None, "SOURCE_KEY_UNBOUND")
    require(key != origin.raw, "TRANSFER_KEY_REUSED")
    data = {"source": source, "share": share, "revision": REVISION,
            "source_key": binding(key, origin.key_id), "config": {}, "storage_guard": {}}
    configs = data["config"]
    for row in await rows(db, "dynamic_configuration", "config_id namespace revision schema_version config"):
        cid, version = row["config_id"], row["schema_version"]
        require(cid in DEFINITIONS or cid in POLICIES, "UNSUPPORTED_CONFIGURATION")
        record = configs[cid] = {"version": version, "revision": row["revision"], "credentials": {}}
        envelopes = await Repository.credentials(db, cid, envelopes=True)
        if cid in POLICIES:
            require(not envelopes and row["namespace"] == "infrastructure", "POLICY_INVALID")
            record["settings"] = check_policy(cid, version, row["config"])
            # decode() may have converted character-based v1 settings into Native V2.
            record["version"] = POLICIES[cid].SCHEMA
            continue
        spec = definition(cid)
        require(version == 2 and spec.namespace == row["namespace"], "CONFIGURATION_VERSION_INVALID")
        settings = _settings(cid, version, row["config"])
        require(set(envelopes) <= dict(spec.slots).keys(), "SLOT_UNKNOWN")
        require(not settings.enabled or spec.required <= envelopes.keys(), "SOURCE_CREDENTIAL_MISSING")
        values = {slot: decrypt(origin, CredentialIdentity(cid, slot, kind, str(settings.endpoint)),
                                envelopes[slot]).get_secret_value()
                  for slot, kind in spec.slots if slot in envelopes}
        if cid in STORAGE:
            # Transfer no source storage endpoints, credentials or authorization.
            record["settings"] = {"enabled": settings.enabled, "timeout_seconds": settings.timeout_seconds}
            names = settings.buckets if cid.endswith("minio") else (settings.database,)
            if ":" in values.get("token", ""):
                names = (*names, values["token"].split(":", 1)[0])
            data["storage_guard"][cid] = [binding(key, name) for name in (*names, *values.values()) if name]
        else:
            record["settings"] = settings.model_dump(mode="json")
            if source == "cdp_v5_prod" and not share and cid in PROVIDERS_BY_ID and values:
                record["settings"]["enabled"] = False
                record["withheld"] = True
            else:
                record["credentials"] = values
    require(STORAGE.keys() <= configs.keys(), "SOURCE_STORAGE_MISSING")
    # Revision zero means unsaved. In particular, saving processing defaults
    # would override per-operation fallbacks.
    for cid, module in POLICIES.items():
        if cid not in configs:
            version, settings = await module.load(db)
            require(version == 0, "POLICY_SNAPSHOT_CONFLICT")
            configs[cid] = {"version": module.SCHEMA, "revision": 0, "credentials": {},
                            "settings": check_policy(cid, module.SCHEMA, settings.model_dump(mode="json"))}
    pending = await db.scalar(text("""SELECT EXISTS(SELECT FROM model_registry WHERE
        attempt_id IS NOT NULL OR model_metadata ? 'feature_attempt')"""))
    require(not pending, "MODEL_VERIFICATION_IN_PROGRESS")
    models = await rows(db, "model_registry", MODEL, "ORDER BY id")
    identities = await rows(db, "model_identities", IDENTITY, "ORDER BY id")
    if not inspect_only:
        # Unverified, inactive seeds, failed probes and abandoned registrations
        # are not current runtime configuration. A verified but disabled model
        # still represents an explicit administrator choice.
        models = [m for m in models if m["enabled"] or m["verification_status"] == "verified"]
        selected = {m["identity_id"] for m in models}
        identities = [identity for identity in identities if identity["id"] in selected]
    profiles = await rows(db, "agent_node_model_profiles", PROFILE, "WHERE lifecycle='active' ORDER BY id")
    defaults, = await rows(db, "system_default_models", DEFAULT)
    for model in models:
        sanitize_metadata(model["model_metadata"])
    data.update(model_registry=models, model_identities=identities, agent_node_model_profiles=profiles,
                defaults=defaults)
    await verify_models(db, data)
    return data


def sanitize_metadata(metadata):
    metadata.pop("feature_last_attempt", None)
    permitted = set(ModelMetadata.model_fields) | {
        "dimension", "capability_verification", "feature_verification",
        "admin_disabled", "legacy_vision_stale", "vision_removed",
    }
    require(metadata.keys() <= permitted, "MODEL_METADATA_UNKNOWN")
    evidence_fields = {
        "checked_at", "digest", "method", "probe_version", "request_count",
        "request_contract_version", "vision_request_contract_version", "success_digest",
        "success_transport_digest", "success_vision_request_digest", "incremental_chunks",
        "tool_choice_mode", "error",
    }
    for evidence in (metadata.get("capability_verification", {}),
                     *metadata.get("feature_verification", {}).values()):
        # Token usage belongs to the source's call telemetry.
        evidence.pop("usage", None)
        require(evidence.keys() <= evidence_fields, "MODEL_EVIDENCE_UNKNOWN")


async def verify_models(db, data):
    """Resolve the effective providers through the same transaction as the registry."""
    settings, _ = await provider_configuration.capture_settings(get_settings(), db=db)
    for model in data["model_registry"]:
        if model["enabled"] or model["verification_status"] == "verified":
            try:
                effective = model_directory.require_eligible(settings, model)
                _, evidence, _, _ = model_directory.public_features(settings, model, effective)
                if any(v["status"] == "stale" for v in evidence.values()):
                    raise Rejected("MODEL_REVERIFICATION_REQUIRED")
            except Exception:
                raise Rejected("MODEL_REVERIFICATION_REQUIRED") from None
    effective = await default_models.read_canonical_defaults(db, settings)
    for slot, (field, _, _) in SLOTS.items():
        if data["defaults"][field]:
            status = (effective if slot in ("chat", "vlm_caption") else effective["knowledge_base"])[slot]
            require(status and status["canonical_selectable"], "DEFAULT_REVERIFICATION_REQUIRED")
    for profile in data["agent_node_model_profiles"]:
        node_model_profiles.Profile.model_validate({name: profile[name] for name in
                                                   node_model_profiles.Profile.model_fields})
        if profile["lifecycle"] == "disabled":
            continue
        status = await node_model_profiles.validate_profile(db, settings, profile)
        require(status["ready"], "PROFILE_REVERIFICATION_REQUIRED")


def report(data):
    return {"schema": REVISION, "identities": len(data["model_identities"]),
            "capabilities": len(data["model_registry"]),
            "verified": sum(r["verification_status"] == "verified" for r in data["model_registry"]),
            "active_profiles": sum(profile["lifecycle"] == "active" for profile in data["agent_node_model_profiles"]),
            "defaults": [kind for kind, (field, _, _) in SLOTS.items() if data["defaults"][field]],
            "defaults_revision": data["defaults"]["row_version"],
            "config_revisions": {cid: row["revision"] for cid, row in data["config"].items()},
            "withheld": [cid for cid, row in data["config"].items() if row.get("withheld")]}


def withhold_models(data, providers):
    """Preserve registrations and declarations, never success against a missing credential."""
    affected = set()
    for identity in data["model_identities"]:
        if identity["provider_id"] in providers:
            identity.update(enabled=False, row_version=identity["row_version"] + 1)
    for model in data["model_registry"]:
        if model["provider_id"] not in providers:
            continue
        affected.add(model["id"])
        model.update(enabled=False, is_default=False, verification_status="pending",
                     verified_policy=None, verified_at=None, row_version=model["row_version"] + 1)
        metadata = model["model_metadata"]
        metadata.pop("capability_verification", None)
        metadata.pop("feature_verification", None)
        for name, state in metadata.get("features", {}).items():
            if state in {"verified", "failed"}:
                metadata["features"][name] = "declared"
    defaults = data["defaults"]
    changed = False
    for model, provider, explicit in SLOTS.values():
        if defaults[provider] in providers or defaults[model] in affected:
            defaults[model] = defaults[provider] = None
            defaults[explicit] = True  # block implicit fallback to another provider
            changed = True
    if changed:
        defaults["row_version"] += 1
    for profile in data["agent_node_model_profiles"]:
        if profile["model_id"] in affected or profile["default_provider_id"] in providers:
            profile.update(lifecycle="disabled", row_version=profile["row_version"] + 1,
                           config_version=profile["config_version"] + 1)


async def prepare(data, key, target, storage, share=False):
    require(data["revision"] == REVISION, "SCHEMA_MISMATCH")
    require({data["source"], target} == ENVIRONMENTS.keys(), "DIRECTION_INVALID")
    require(share is data["share"] and (not share or target == "cdp_v5_dev"), "SHARING_NOT_AUTHORIZED")
    require(set(storage) == {"minio", "milvus"}, "STORAGE_INVALID")
    require(set(data["config"]) <= DEFINITIONS.keys() | POLICIES.keys()
            and POLICIES.keys() | STORAGE.keys() <= data["config"].keys(), "CONFIGURATION_INVALID")
    data = copy.deepcopy(data)
    withheld = set()
    for cid, row in data["config"].items():
        config, secrets = row["settings"], row["credentials"]
        if cid in POLICIES:
            require(not secrets and row["revision"] >= 0, "POLICY_INVALID")
            row["settings"] = check_policy(cid, row["version"], config)
            row["version"] = POLICIES[cid].SCHEMA
            continue
        spec = definition(cid)
        require(row["revision"] > 0 and row["version"] == 2, "CONFIGURATION_VERSION_INVALID")
        name = PROVIDERS_BY_ID.get(cid, cid.split(".")[1])
        if cid in STORAGE:
            supplied = storage[name]
            require(set(supplied) == STORAGE[cid] and all(
                isinstance(v, str) and v and v.strip() == v for v in supplied.values()), "STORAGE_INVALID")
            require(not secrets and set(config) == {"enabled", "timeout_seconds"}, "SOURCE_STORAGE_FORBIDDEN")
            for field, value in supplied.items():
                if field != "endpoint":
                    require(binding(key, value) not in data["storage_guard"][cid], "SOURCE_STORAGE_REUSED")
                (secrets if field in dict(spec.slots) else config)[field] = value
            if name == "milvus":
                require(config["database"] == ENVIRONMENTS[target], "MILVUS_DATABASE_INVALID")
                principal = secrets["token"].split(":", 1)[0]
                require(binding(key, principal) not in data["storage_guard"][cid], "SOURCE_STORAGE_REUSED")
            row["revision"] += 1
        settings = _settings(cid, row["version"], config)
        require(secrets.keys() <= dict(spec.slots).keys()
                and (not settings.enabled or spec.required <= secrets.keys()), "CREDENTIAL_INVALID")
        for value in secrets.values():
            Replace(action="REPLACE", value=value)
        if spec.namespace == "provider":
            if target == "cdp_v5_dev" and not share:
                require(not secrets, "SHARING_NOT_AUTHORIZED")
            if row.get("withheld"):
                require(target == "cdp_v5_dev" and not share and not settings.enabled, "SHARING_INVALID")
                withheld.add(name)
                row["revision"] += 1
            if settings.enabled:
                provider_configuration.parse_candidate(name, settings)
        else:
            owned_resources(settings)
            await authorize(name, settings.endpoint)
            if name == "mineru" and settings.vlm_server_url is not None:
                await authorize("mineru_vlm", settings.vlm_server_url)
        row["settings"] = settings.model_dump(mode="json")
    withhold_models(data, withheld)
    return data


EMPTY_TABLES = """
    dynamic_configuration dynamic_credentials dynamic_config_events model_identities model_registry
    model_registry_events model_registry_archive agent_node_model_profiles agent_node_model_profile_events
    identity_sessions resource_grants v5_knowledge_bases kb_documents v5_documents v5_document_source_versions
    v5_document_kb_links v5_document_update_jobs v5_runs v5_versions v5_chunk_builds v5_chunks v5_embeddings
    v5_index_versions model_calls stored_objects assets knowledge_bases documents source_files processing_runs
""".split()


async def check_empty(db):
    for cid in sorted(DEFINITIONS.keys() | POLICIES.keys()):
        await DynamicConfiguration.lock_record(db, cid)
    row, = await rows(db, "system_default_models", DEFAULT, "FOR UPDATE")
    require(row["row_version"] == 1 and not any(row[field] for field, _, _ in SLOTS.values()),
            "TARGET_DEFAULTS_NOT_EMPTY")
    for table in EMPTY_TABLES:
        require(not await db.scalar(text(f"SELECT EXISTS (SELECT FROM {table})")), "TARGET_NOT_EMPTY")


async def install_config(db, store, data, key):
    destination = await master_key(db, store, initialize=True)
    require(key != destination.raw and binding(key, destination.key_id) != data["source_key"],
            "MASTER_KEY_NOT_INDEPENDENT")
    for cid, row in data["config"].items():
        revision, version = row["revision"], row["version"]
        settings, secrets = row["settings"], row["credentials"]
        if not revision:
            actual_revision, actual = await POLICIES[cid].load(db)
            require(not actual_revision and actual.model_dump(mode="json") == settings,
                    "POLICY_DEFAULT_MISMATCH")
            continue
        namespace = "infrastructure" if cid in POLICIES else definition(cid).namespace
        await Repository.write_record(db, cid, namespace, revision, settings, ACTOR, schema_version=version)
        for slot, value in secrets.items():
            identity = CredentialIdentity(cid, slot, dict(definition(cid).slots)[slot], settings["endpoint"])
            await Repository.write_credential(db, encrypt(destination, identity, SecretStr(value)))
        await Repository.write_event(db, cid, revision, ACTOR, {}, settings,
                                     {slot: "REPLACE" for slot in secrets}, None, schema_version=version)
        for slot, envelope in (await Repository.credentials(db, cid, envelopes=True)).items():
            identity = CredentialIdentity(cid, slot, dict(definition(cid).slots)[slot], settings["endpoint"])
            require(decrypt(destination, identity, envelope).get_secret_value() == secrets[slot],
                    "CREDENTIAL_READBACK_FAILED")


async def install_models(db, data):
    for table, fields in TABLES.items():
        cols = ",".join(fields.split())
        await db.execute(text(f"""INSERT INTO {table} ({cols})
            SELECT {cols} FROM jsonb_populate_recordset(NULL::{table}, CAST(:payload AS jsonb))"""),
            {"payload": encode(data[table]).decode()})
        actual = await rows(db, table, fields, "ORDER BY id")
        require(encode(actual) == encode(data[table]), "REGISTRY_READBACK_FAILED")
        data[table] = actual
    for model in data["model_registry"]:
        await model_directory.record_event(db, model["id"], ACTOR, "configuration_imported",
                                           details={"row_version": model["row_version"]})
    await db.execute(text("""INSERT INTO agent_node_model_profile_events
        (id,profile_id,actor,row_version,config_version,lifecycle)
        SELECT gen_random_uuid(),id,:actor,row_version,config_version,lifecycle
        FROM agent_node_model_profiles"""), {"actor": ACTOR})
    defaults = data["defaults"]
    defaults["row_version"] = max(2, defaults["row_version"])
    updates = ",".join(f"{field}=incoming.{field}" for field in DEFAULT.split())
    result = await db.execute(text(f"""UPDATE system_default_models d
        SET {updates}, updated_by=:actor, updated_at=now()
        FROM jsonb_populate_record(NULL::system_default_models, CAST(:payload AS jsonb)) incoming
        WHERE d.singleton AND d.row_version=1"""),
        {"actor": ACTOR, "payload": encode(defaults).decode()})
    require(result.rowcount == 1, "DEFAULT_VERSION_CONFLICT")
    await default_models._record_default_event(
        db, slot="migration", actor=ACTOR, row_version=defaults["row_version"],
        previous_binding={}, next_binding=json.loads(encode(defaults)))
    await verify_models(db, data)


async def install(db, store, data, key):
    await check_empty(db)
    await install_config(db, store, data, key)
    await install_models(db, data)
    return report(data)


async def run(args):
    if args.action != "inspect":
        if args.action == "keygen":
            create(args.key, os.urandom(32))
            return {"key_created": True}
        require(args.key.parent.resolve() != args.bundle.parent.resolve(), "SEPARATE_KEY_REQUIRED")
        key = read(args.key, 32)
        require(len(key) == 32, "TRANSFER_KEY_INVALID")
    store = bootstrap_store()
    require(store.root == Path("/app/bootstrap-data/bootstrap"), "BOOTSTRAP_PATH_INVALID")
    pair = store.load()
    require(pair is not None, "BOOTSTRAP_REQUIRED")
    target, _ = pair
    target.require_role(V5_APP)
    host = "cdp-v5-prod-postgres-1" if V5_DB == "cdp_v5_prod" else "cdp-v5-dev-postgres-1"
    require(target.host == host, "BOOTSTRAP_TARGET_INVALID")
    if args.action == "import":
        data = await prepare(unseal(key, read(args.bundle)), key, V5_DB,
                             json.loads(read(args.storage, 65536), object_pairs_hook=unique),
                             args.share_provider_credentials)
    manager = get_database_manager()
    try:
        async with manager.engine.begin() as db:
            await db.execute(text("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE" if args.action == "import"
                                  else "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            await db.execute(text("SET LOCAL lock_timeout = '5s'"))
            await db.execute(text("SET LOCAL statement_timeout = '30s'"))
            status = await pg.inspect_connection(db)
            require(status.state == "DATABASE_READY" and status.revision == REVISION
                    and status.server_version // 10000 == 17, "DATABASE_NOT_READY")
            if args.action == "import":
                return await install(db, store, data, key)
            if args.action == "inspect":
                if not await db.scalar(text("SELECT EXISTS (SELECT FROM dynamic_configuration)")):
                    return {"schema": REVISION, "configuration": "empty"}
                return report(await snapshot(db, store, V5_DB, os.urandom(32), V5_DB == "cdp_v5_prod",
                                             inspect_only=True))
            data = await snapshot(db, store, V5_DB, key, args.share_provider_credentials)
        create(args.bundle, seal(key, data))
        return report(data)
    finally:
        await manager.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("inspect")
    sub.add_parser("keygen").add_argument("--key", type=Path, required=True)
    for mode in ("export", "import"):
        command = sub.add_parser(mode)
        command.add_argument("--key", type=Path, required=True)
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--share-provider-credentials", action="store_true",
                             help="Production to development only, requires explicit authorization on both ends")
        if mode == "import":
            command.add_argument("--storage", type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        result = asyncio.run(run(args))
    except Exception as exc:
        # Exception messages from drivers and validators can contain credentials.
        error = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
        print(json.dumps({"action": args.action, "error": error}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

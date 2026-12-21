"""Persisted per-node model bindings and the future graph invocation boundary."""
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.schemas.chat import Contract, GenerationOptions, InvocationContext, Key
from app.schemas.model_dispatch import ModelFeature, ProviderID
from app.services import chat_gateway, model_directory as directory
from app.services.model_registry import ModelError, fingerprint
from app.services.workflow_manifests import (
    DEFAULT_PROFILE, LEGACY_GRAPH_VERSION, PRIMARY_BINDING, ModelSlot, WorkflowManifest, WorkflowNode, get_workflow,
)

_BINDING_FIELDS = ("graph_key", "graph_version", "profile_key", "node_key", "binding_key")


class Profile(Contract):
    graph_key: Key
    graph_version: Key = LEGACY_GRAPH_VERSION
    profile_key: Key = DEFAULT_PROFILE
    node_key: Key
    binding_key: Key = PRIMARY_BINDING
    profile_name: str = Field(min_length=1, max_length=200)
    capability: Literal["chat", "vlm_caption"]
    model_id: UUID | None = None
    default_provider_id: ProviderID | None = None
    required_features: tuple[ModelFeature, ...] = Field(default=(), max_length=5)
    generation_options: GenerationOptions = Field(default_factory=GenerationOptions)
    lifecycle: Literal["draft", "active", "disabled"] = "draft"
    row_version: int | None = Field(default=None, ge=1)


class NodeSnapshot(Contract):
    graph_key: Key
    graph_version: Key
    node_key: Key
    profile_id: UUID
    profile_key: Key = DEFAULT_PROFILE
    binding_key: Key = PRIMARY_BINDING
    profile_version: int
    identity_id: UUID
    model_id: UUID
    provider_id: str
    api_model_name: str
    capability: Literal["chat", "vlm_caption"]
    model_fingerprint: str
    provider_policy: str
    required_features: tuple[ModelFeature, ...]
    generation_options_json: str
    digest: str


class WorkflowSnapshot(Contract):
    graph_key: Key
    graph_version: Key
    profile_key: Key
    bindings: tuple[NodeSnapshot, ...]
    configuration_version: str

    def binding(self, node_key, binding_key=PRIMARY_BINDING):
        for snapshot in self.bindings:
            if (snapshot.node_key, snapshot.binding_key) == (node_key, binding_key):
                return snapshot
        raise directory.DirectoryError("PROFILE_NOT_FOUND", 404)


async def require_workflow_schema(conn):
    if not (await conn.execute(text("""SELECT EXISTS (SELECT 1 FROM pg_attribute
        WHERE attrelid=to_regclass('public.agent_node_model_profiles') AND attname='binding_key' AND NOT attisdropped)
    """))).scalar_one():
        raise directory.DirectoryError("WORKFLOW_BINDINGS_MIGRATION_REQUIRED", 503)


def _manifest_requirements(profile):
    if profile["graph_version"] == LEGACY_GRAPH_VERSION:
        if (profile["profile_key"], profile["binding_key"]) != (DEFAULT_PROFILE, PRIMARY_BINDING):
            raise directory.DirectoryError("WORKFLOW_LEGACY_BINDING_SCOPE_INVALID", 422)
        return profile
    slot = get_workflow(profile["graph_key"], profile["graph_version"]).slot(profile["node_key"], profile["binding_key"])
    if slot.capability != profile["capability"]:
        raise directory.DirectoryError("WORKFLOW_SLOT_CAPABILITY_MISMATCH", 422)
    return {**profile, "required_features": sorted(set(profile["required_features"]) | set(slot.required_features))}


def _profile_snapshot(profile, model, graph_version):
    value = {"graph_key": profile["graph_key"], "graph_version": graph_version, "node_key": profile["node_key"],
             "profile_key": profile["profile_key"], "binding_key": profile["binding_key"],
             "profile_id": str(profile["id"]), "profile_version": profile["config_version"],
             "identity_id": str(profile["identity_id"]), "model_id": str(model.registry_id),
             "provider_id": model.provider, "api_model_name": model.model, "capability": model.purpose,
             "model_fingerprint": model.task_snapshot()["semantic_fingerprint"],
             "provider_policy": directory.policy_digest(model),
             "required_features": profile["required_features"],
             "generation_options_json": GenerationOptions.model_validate(profile["generation_options"]).model_dump_json(
                 by_alias=True)}
    return NodeSnapshot(**value, digest=fingerprint(value))


def _validate_caption_workflow_contract(capability, required_features, options):
    """A legacy Caption slot is image-only, not a second text-feature authority.

    Do not translate a saved Caption binding to Chat implicitly: doing so would
    change its immutable execution identity. A graph needing advanced features
    must explicitly use a Chat slot (and pass image admission when applicable).
    Plain Caption slots and their original generation budgets remain compatible.
    """
    if capability != "vlm_caption":
        return
    if (required_features or options.streaming or options.thinking == "enabled" or
            options.reasoning_effort is not None or options.response_format.type != "text"):
        raise directory.DirectoryError("PROFILE_TEXT_FEATURE_REQUIRES_CHAT", 422)


def _validate_caption_workflow_messages(model, messages, tool_options):
    # Tools and replayed assistant state can be supplied at invocation time,
    # outside the persisted profile's GenerationOptions.
    if model.purpose == "vlm_caption" and (
            tool_options.get("tools") or tool_options.get("tool_choice") is not None or
            tool_options.get("verify_reasoning") or tool_options.get("_feature") is not None or
            tool_options.get("_capture_ephemeral_reasoning") is not None or
            any(message.role == "tool" or message.tool_calls or message.reasoning is not None
                for message in messages)):
        raise directory.DirectoryError("PROFILE_TEXT_FEATURE_REQUIRES_CHAT", 422)


async def _resolve_binding(conn, settings, profile, *, allow_hidden=False, lock=False):
    options = GenerationOptions.model_validate(profile["generation_options"])
    _validate_caption_workflow_contract(profile["capability"], profile["required_features"], options)
    if profile.get("model_id") and profile.get("default_provider_id"):
        raise directory.DirectoryError("PROFILE_MODEL_REFERENCE_AMBIGUOUS", 422)
    if not profile.get("model_id") and not profile.get("default_provider_id"):
        raise directory.DirectoryError("PROFILE_MODEL_REQUIRED", 422)
    if profile.get("model_id"):
        row = await directory.get_model(conn, profile["model_id"], share=lock)
        if row["capability"] != profile["capability"]:
            raise directory.DirectoryError("MODEL_NOT_ALLOWED_FOR_PURPOSE", 422)
        if row["verification_status"] != "verified" and (await directory.identity_row(conn, row["identity_id"]))["enabled"]:
            raise directory.DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
    model = await directory.select_business(
        conn, settings, profile["capability"], provider=profile.get("default_provider_id"),
        model_id=profile.get("model_id"), allow_hidden=allow_hidden, lock=lock, affected_operation="agent_node",
    )
    row = await directory.get_model(conn, model.registry_id)
    if row["verification_status"] != "verified":
        raise directory.DirectoryError("MODEL_VERIFICATION_REQUIRED", 422)
    features = chat_gateway.feature_states(model)
    for name in profile["required_features"]:
        if features.get(name) != "verified":
            raise directory.DirectoryError(f"PROFILE_FEATURE_NOT_VERIFIED_{name.upper()}", 422)
    chat_gateway.validate_options(model, options)
    return model, row["identity_id"]


async def validate_profile(conn, settings, profile, *, allow_hidden=False):
    try:
        model, identity_id = await _resolve_binding(conn, settings, _manifest_requirements(profile), allow_hidden=allow_hidden)
    except ModelError as exc:
        return {"ready": False, "reason": str(exc)}
    return {"ready": True, "reason": None, "model_id": model.registry_id, "identity_id": identity_id,
            "provider_id": model.provider}


async def read_profile(conn, profile_id):
    row = (await conn.execute(text("SELECT * FROM agent_node_model_profiles WHERE id=:id"),
                              {"id": profile_id})).mappings().one_or_none()
    if row is None:
        raise directory.DirectoryError("PROFILE_NOT_FOUND", 404)
    return dict(row)


async def profile_status(conn, settings, profile):
    validation = await validate_profile(conn, settings, profile, allow_hidden=bool(profile["model_id"]))
    return {**profile, "readiness": validation,
            "executable": profile["lifecycle"] == "active" and validation["ready"]}


async def list_profiles(conn, settings, graph_key=None, graph_version=None, profile_key=None):
    await require_workflow_schema(conn)
    rows = (await conn.execute(text("""
        SELECT * FROM agent_node_model_profiles
        WHERE (CAST(:key AS varchar) IS NULL OR graph_key=:key)
          AND (CAST(:version AS varchar) IS NULL OR graph_version=:version)
          AND (CAST(:profile AS varchar) IS NULL OR profile_key=:profile)
        ORDER BY graph_key,graph_version,profile_key,node_key,binding_key
    """), {"key": graph_key, "version": graph_version, "profile": profile_key})).mappings().all()
    return [await profile_status(conn, settings, dict(row)) for row in rows]


async def legacy_workflows(conn):
    await require_workflow_schema(conn)
    rows = (await conn.execute(text("""SELECT graph_key,node_key,capability FROM agent_node_model_profiles
                                    WHERE graph_version='legacy' ORDER BY graph_key,node_key"""))).mappings()
    groups = {}
    for row in rows:
        node = WorkflowNode(node_key=row["node_key"], model_slots=(ModelSlot(capability=row["capability"]),))
        groups.setdefault(row["graph_key"], []).append(node)
    return [WorkflowManifest(graph_key=graph, graph_version=LEGACY_GRAPH_VERSION, title=graph,
                             kind="legacy", nodes=tuple(nodes)) for graph, nodes in groups.items()]


async def save_profile(conn, settings, actor, draft: Profile, profile_id=None):
    await require_workflow_schema(conn)
    values = draft.model_dump(mode="json", by_alias=True, exclude={"row_version"})
    _manifest_requirements(values)
    values["model_id"] = draft.model_id
    values["required_features"] = sorted(set(draft.required_features))
    if draft.model_id and draft.default_provider_id:
        raise directory.DirectoryError("PROFILE_MODEL_REFERENCE_AMBIGUOUS", 422)
    values["identity_id"] = None
    if draft.model_id:
        model_row = await directory.get_model(conn, draft.model_id, share=True)
        values["identity_id"] = model_row["identity_id"]
    elif draft.default_provider_id:
        await conn.execute(text("""SELECT id FROM model_registry
            WHERE provider_id=:provider AND capability=:capability AND is_default FOR SHARE
        """), {"provider": draft.default_provider_id, "capability": draft.capability})
    previous = await read_profile(conn, profile_id) if profile_id else None
    if previous and any(previous[key] != values[key] for key in _BINDING_FIELDS):
        raise directory.DirectoryError("PROFILE_NODE_IDENTITY_IMMUTABLE", 422)
    if draft.lifecycle == "active":
        await _resolve_binding(conn, settings, _manifest_requirements(values), lock=True,
                               allow_hidden=bool(previous and previous["model_id"] == draft.model_id))
    fields = tuple(values)
    if profile_id is None:
        columns = ", ".join(fields)
        binds = ", ".join(f":{key}" for key in fields)
        statement = f"""INSERT INTO agent_node_model_profiles (id,{columns}) VALUES (:id,{binds})
                        ON CONFLICT ON CONSTRAINT uq_workflow_model_binding DO NOTHING RETURNING *"""
        values["id"] = uuid4()
    else:
        updates = ", ".join(f"{key}=:{key}" for key in fields)
        config_changes = any(previous[key] != values[key] for key in (
            "model_id", "default_provider_id", "capability", "required_features", "generation_options", "lifecycle",
        ))
        statement = f"""UPDATE agent_node_model_profiles SET {updates},row_version=row_version+1,
                        config_version=config_version+:increment,updated_at=clock_timestamp()
                        WHERE id=:id AND row_version=:expected RETURNING *"""
        values.update(id=profile_id, expected=draft.row_version, increment=int(config_changes))
    result = (await conn.execute(text(statement).bindparams(bindparam("required_features", type_=JSONB),
                        bindparam("generation_options", type_=JSONB)), values)).mappings().one_or_none()
    if result is None:
        if profile_id:
            raise directory.DirectoryError("PROFILE_ROW_VERSION_MISMATCH", 412)
        raise directory.DirectoryError("PROFILE_NODE_ALREADY_EXISTS")
    await conn.execute(text("""INSERT INTO agent_node_model_profile_events
        (id,profile_id,actor,row_version,config_version,lifecycle)
        VALUES (:id,:profile_id,:actor,:row_version,:config_version,:lifecycle)
    """), {**result, "id": uuid4(), "profile_id": result["id"], "actor": actor})
    return await profile_status(conn, settings, dict(result))


class NodeModelService:
    def __init__(self, engine, settings):
        self.engine = engine
        self.settings = settings

    async def _resolve(self, conn, profile, graph_version):
        if profile["lifecycle"] != "active":
            raise directory.DirectoryError("PROFILE_NOT_ACTIVE", 409)
        profile = _manifest_requirements(profile)
        model, identity_id = await _resolve_binding(conn, self.settings, profile,
                                                    allow_hidden=bool(profile["model_id"]))
        return _profile_snapshot({**profile, "identity_id": identity_id}, model, graph_version)

    async def resolve_node_model(self, graph_key, node_key, graph_version, *, profile_key=DEFAULT_PROFILE,
                                 binding_key=PRIMARY_BINDING):
        async with self.engine.connect() as conn:
            await require_workflow_schema(conn)
            row = (await conn.execute(text("""SELECT * FROM agent_node_model_profiles
                WHERE graph_key=:graph AND graph_version=:version AND profile_key=:profile
                  AND node_key=:node AND binding_key=:binding"""),
                {"graph": graph_key, "version": graph_version, "profile": profile_key,
                 "node": node_key, "binding": binding_key})).mappings().one_or_none()
            if row is None:
                raise directory.DirectoryError("PROFILE_NOT_FOUND", 404)
            return await self._resolve(conn, row, graph_version)

    async def _build_snapshots(self, graph_key, graph_version, profile_key, slots):
        async with self.engine.begin() as conn:
            await conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            await require_workflow_schema(conn)
            rows = (await conn.execute(text("""SELECT * FROM agent_node_model_profiles
                WHERE graph_key=:graph AND graph_version=:version AND profile_key=:profile"""),
                {"graph": graph_key, "version": graph_version, "profile": profile_key})).mappings().all()
            by_slot = {(row["node_key"], row["binding_key"]): row for row in rows}
            if any(key not in by_slot for key in slots):
                raise directory.DirectoryError("PROFILE_NOT_FOUND", 404)
            return tuple([await self._resolve(conn, by_slot[key], graph_version) for key in slots])

    async def build_execution_model_snapshot(self, graph_key, graph_version, node_keys, *, profile_key=DEFAULT_PROFILE):
        slots = tuple((key, PRIMARY_BINDING) for key in node_keys)
        if not slots:
            raise directory.DirectoryError("PROFILE_NOT_FOUND", 404)
        return await self._build_snapshots(graph_key, graph_version, profile_key, slots)

    async def build_workflow_snapshot(self, graph_key, graph_version, *, profile_key=DEFAULT_PROFILE):
        manifest = get_workflow(graph_key, graph_version)
        slots = sorted((node.node_key, slot.binding_key) for node in manifest.nodes for slot in node.model_slots)
        bindings = await self._build_snapshots(graph_key, graph_version, profile_key, slots)
        version = fingerprint({"graph_key": graph_key, "graph_version": graph_version, "profile_key": profile_key,
                               "bindings": [snapshot.digest for snapshot in bindings]})
        return WorkflowSnapshot(graph_key=graph_key, graph_version=graph_version, profile_key=profile_key,
                                bindings=bindings, configuration_version=version)

    async def _admit(self, snapshot, context, *, require_vision=False):
        snapshot_data = snapshot.model_dump(mode="json", exclude={"digest"})
        if not {"profile_key", "binding_key"} & snapshot.model_fields_set:
            snapshot_data.pop("profile_key")
            snapshot_data.pop("binding_key")
        if fingerprint(snapshot_data) != snapshot.digest:
            raise directory.DirectoryError("PROFILE_SNAPSHOT_DIGEST_MISMATCH", 422)
        attributes = {key: getattr(snapshot, key) for key in (*_BINDING_FIELDS, "profile_version")}
        if any(getattr(context, key) not in {None, value} for key, value in attributes.items()):
            raise directory.DirectoryError("PROFILE_CONTEXT_MISMATCH", 422)
        options = GenerationOptions.model_validate_json(snapshot.generation_options_json)
        async with self.engine.connect() as conn:
            model, identity_id = await _resolve_binding(conn, self.settings, {
                "capability": snapshot.capability, "model_id": snapshot.model_id,
                "generation_options": options.model_dump(mode="json", by_alias=True),
                "required_features": snapshot.required_features,
            }, allow_hidden=True)
            if (identity_id != snapshot.identity_id or
                model.task_snapshot()["semantic_fingerprint"] != snapshot.model_fingerprint or
                directory.policy_digest(model) != snapshot.provider_policy):
                raise directory.DirectoryError("PROFILE_MODEL_IDENTITY_CHANGED", 409)
            if require_vision and model.purpose == "chat":
                model = await directory.admit_chat_vision(conn, self.settings, model)
        return model, options, context.model_copy(update=attributes)

    async def invoke_node_model(self, snapshot, messages, context=InvocationContext(), **tool_options):
        model, options, context = await self._admit(
            snapshot, context, require_vision=chat_gateway.has_image_input(messages))
        _validate_caption_workflow_messages(model, messages, tool_options)
        return await chat_gateway.invoke_chat(model, messages, options, context, **tool_options)

    async def stream_node_model(self, snapshot, messages, context=InvocationContext(), **tool_options):
        from contextlib import aclosing

        model, options, context = await self._admit(
            snapshot, context, require_vision=chat_gateway.has_image_input(messages))
        _validate_caption_workflow_messages(model, messages, tool_options)
        if not options.streaming:
            raise directory.DirectoryError("PROFILE_STREAMING_DISABLED", 422)
        async with aclosing(chat_gateway.stream_chat(model, messages, options, context, **tool_options)) as stream:
            async for event in stream:
                yield event

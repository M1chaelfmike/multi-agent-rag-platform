"""Freeze public business configuration using the current V5 model registry."""
import os
import re
from typing import get_args

from fastapi import HTTPException
from pydantic import ValidationError

from app.schemas.chat import GenerationOptions, ResponseFormat
from app.schemas.workflow import CURRENT_GRAPH, AgentRole, ChatOptions, EventKind, ExecutionKey, WorkflowConfig
from app.services import chat_gateway, model_directory as directory, retrieval_configuration
from app.services.default_models import resolve_global_default_chat
from app.services.embedding_profile import load_embedding_profile_catalog
from app.services.model_registry import ModelError
from app.services.provider_configuration import provider_operation
from app.services.retrieval_runtime import resolve_reranker_info

from .prompts import TEMPLATES, render_prompt

PROMPT_IDS = {spec.key: spec.id for spec in TEMPLATES.values()}
VARIABLES = {spec.key: list(spec.variables) for spec in TEMPLATES.values()}
INHERITS = {"correction": "generation", "system": "direct"}
DEFAULTS = {"rewrite": (0.2, 512), "generation": (0.3, 2048), "verification": (0, None)}
ROLES = get_args(AgentRole)
STRUCTURED = {"intent", "rewrite", "evaluation", "verification", *ROLES}
INHERITABLE = {"thinking", "reasoning_effort"}


def managed_workbench():
    # Only explicitly declared targets can host the executor. Standalone archives
    # continue to support historical experiment CRUD without an execution host.
    return os.getenv("CDP_DEPLOYMENT_TARGET") in {"production", "development"} or os.getenv("CDP_DATABASE_BOOTSTRAP") == "1"


def defaults():
    # Do not change the schema's missing-field interpretation for historical snapshots.
    if managed_workbench():
        return WorkflowConfig(strategy="strict_rag", allow_fallback=False, thinking="disabled")
    return WorkflowConfig()


def templates():
    return {spec.key: spec.business for spec in TEMPLATES.values()}


def validate_prompt(key, template):
    if not template or not template.strip():
        raise ValueError("PROMPT_REQUIRED")
    try:
        render_prompt(PROMPT_IDS[key], dict.fromkeys(VARIABLES[key]), business=template)
    except (KeyError, ValueError):
        raise ValueError("PROMPT_VARIABLE_INVALID") from None


def resolve_options(config: WorkflowConfig, key: str) -> ChatOptions:
    """Resolve individual overrides on a copy. A null prompt restores this slot's B1 text."""
    parent = INHERITS.get(key, key)
    options = config.nodes.get(parent, ChatOptions())
    overrides = config.nodes.get(key, ChatOptions())
    temp, limit = DEFAULTS.get(parent, (None, None))
    values = dict(model_id=config.chat_model_id, max_tokens=limit,
                  thinking=config.thinking, reasoning_effort=config.reasoning_effort,
                  streaming=config.streaming if parent in ("generation", "direct") else False)
    for layer in (options, overrides):
        for name, value in layer.model_dump(exclude_none=True, exclude={"prompt"}).items():
            if name not in INHERITABLE or value != "inherit":
                values[name] = value
    prompt = overrides.prompt if overrides.prompt is not None else TEMPLATES[PROMPT_IDS[key]].business
    resolved = ChatOptions(**values, prompt=prompt)
    if resolved.temperature is None and temp is not None:
        resolved.temperature = temp
        resolved._implicit_temperature = True
    return resolved


def merge(base, overrides):
    merged = dict(base)
    for name, value in overrides.items():
        merged[name] = merge(base.get(name, {}), value) if isinstance(value, dict) else value
    return merged


def effective(base, patch):
    try:
        merged = merge(base, patch)
        if patch.get("evaluation") == "rules" and "no_score" not in patch:
            merged["no_score"] = "rules"
        return WorkflowConfig.model_validate(merged)
    except ValidationError as exc:
        raise HTTPException(422, {"code": "CONFIG_INVALID", "fields": [
            ".".join(map(str, e["loc"])) for e in exc.errors()]}) from None


def workflow_efforts(model):
    # A compatible endpoint alone doesn't establish support for the official tiers.
    if (model.adapter == "deepseek_chat" and (model.provider, model.model) != ("deepseek", "deepseek-flash")
            and not (model.metadata or {}).get("reasoning_efforts")):
        return []
    return chat_gateway.reasoning_efforts(model)


def generation_capabilities(model):
    """Business projection only. Use current feature digests, never just a model label."""
    states = chat_gateway.feature_states(model)
    profile = chat_gateway.adapter_profile(model.adapter)
    allowed = (model.metadata or {}).get("generation_parameters")
    enabled = states["reasoning"] == "verified" and (allowed is None or "thinking" in allowed)
    return dict(
        adapter=model.adapter, features={k: states[k] for k in ("reasoning", "json_object", "streaming")},
        can_enable=enabled, can_disable=enabled and chat_gateway.should_disable_thinking_for_probe(model),
        reasoning_efforts=workflow_efforts(model) if enabled else [],
        temperature_conflict=profile.forbids_temperature_when_thinking,
        thinking_on_by_default=(chat_gateway.temperature_conflicts(model, GenerationOptions())
                                if profile.forbids_temperature_when_thinking else None),
        max_output_tokens=(model.metadata or {}).get("max_output_tokens"),
        timeout_seconds=model.timeout_seconds,
    )


async def capabilities(db):
    async with provider_operation(db=db, fresh=True) as settings:
        models = await directory.business_choices(db, settings, chat_capabilities=generation_capabilities)
        try:
            default_id = (await resolve_global_default_chat(db, settings)).registry_id
        except ModelError:
            default_id = None
        profiles = await load_embedding_profile_catalog(db)
        _, retrieval = await retrieval_configuration.load(db)
        return dict(graph_version=CURRENT_GRAPH, executor_available=False,
                    default_chat_model_id=default_id,
                    nodes=get_args(ExecutionKey), events=get_args(EventKind), modes=retrieval.modes,
                    models=[m for m in models if m["purpose"] in ("chat", "reranker", "embedding")],
                    profiles=[p.public() for p in profiles.profiles],
                    defaults=defaults(), variables=VARIABLES, prompts=templates(),
                    prompt_ids=PROMPT_IDS, inherits=INHERITS, generation_defaults=DEFAULTS)


async def binding(db, model, *, share=True):
    row = await directory.get_model(db, model.registry_id, share=share)
    identity = await directory.identity_row(db, row["identity_id"])
    if not all(x["enabled"] and x["visible"] for x in (identity, row)):
        raise ModelError("MODEL_NOT_SELECTABLE")
    if row["verification_status"] != "verified" or row["attempt_id"]:
        raise ModelError("MODEL_VERIFICATION_REQUIRED")
    result = dict(registry_id=str(model.registry_id), identity_id=str(row["identity_id"]),
                provider=model.provider, model=model.model, capability=model.purpose,
                provider_revision=model.provider_revision, revision=(model.metadata or {}).get("model_revision"),
                context_tokens=model.context_tokens, policy_digest=directory.policy_digest(model),
                semantic_fingerprint=model.task_snapshot()["semantic_fingerprint"])
    if model.purpose == "chat":
        result["generation_capabilities"] = generation_capabilities(model)
    return result


async def chat_binding(db, settings, key, options):
    selected = options.model_id
    if selected:
        model = await directory.select_business(db, settings, "chat", model_id=selected,
                                                affected_operation="agent_node")
    else:
        model = await resolve_global_default_chat(db, settings)
    structured = key in STRUCTURED
    stream = options.streaming
    states = chat_gateway.feature_states(model)
    # Root inherit reproduces E1.1, including omission on P07/P08 and unverified models.
    thinking = options.thinking
    effort = options.reasoning_effort
    allowed = (model.metadata or {}).get("generation_parameters")
    if thinking == "inherit":
        concise = (key not in ("direct", "system") and states.get("reasoning") == "verified"
                   and chat_gateway.should_disable_thinking_for_probe(model))
        thinking = "disabled" if concise else None
    elif thinking == "provider_default":
        thinking = None
    elif states.get("reasoning") != "verified":
        raise ModelError("MODEL_FEATURE_NOT_VERIFIED_REASONING")
    elif (allowed is not None and "thinking" not in allowed) or (
            thinking == "disabled" and not chat_gateway.should_disable_thinking_for_probe(model)):
        raise ModelError("MODEL_THINKING_UNSUPPORTED")
    if effort in ("inherit", "provider_default"):
        effort = None
    elif thinking != "enabled":
        raise ModelError("MODEL_REASONING_EFFORT_REQUIRES_THINKING")
    elif effort not in workflow_efforts(model):
        raise ModelError("MODEL_REASONING_EFFORT_UNSUPPORTED")
    params = GenerationOptions(
        temperature=options.temperature, max_tokens=options.max_tokens, streaming=stream,
        thinking=thinking, reasoning_effort=effort,
        response_format=ResponseFormat(type="json_object" if structured else "text"))
    if options._implicit_temperature and chat_gateway.temperature_conflicts(model, params):
        params = params.model_copy(update={"temperature": None})
    try:
        chat_gateway.validate_options(model, params)
    except ModelError as exc:
        if str(exc) == "MODEL_GENERATION_PARAMETER_UNSUPPORTED" and allowed is not None:
            for field, used in (("temperature", params.temperature is not None), ("max_tokens", params.max_tokens is not None),
                                ("streaming", stream), ("response_format", structured)):
                if used and field not in allowed:
                    raise ModelError(f"MODEL_PARAMETER_UNSUPPORTED_{field.upper()}") from None
        raise
    for feature, required in (("json_object", structured), ("streaming", stream)):
        if required and states.get(feature) != "verified":
            raise ModelError("MODEL_FEATURE_NOT_VERIFIED_" + feature.upper())
    maximum = (model.metadata or {}).get("max_output_tokens")
    if params.max_tokens and maximum and params.max_tokens > maximum:
        raise ModelError("MODEL_OUTPUT_LIMIT")
    return {**await binding(db, model), "parameters": params.model_dump(mode="json", by_alias=True)}


def error_field(code):
    for name in ("reasoning_effort", "temperature", "max_tokens", "streaming", "thinking"):
        if name.upper() in code:
            return name
    if code.endswith("REASONING"):
        return "thinking"
    return "max_tokens" if code == "MODEL_OUTPUT_LIMIT" else "model_id"


async def preflight(db, config):
    errors, bindings = [], {}
    raw = config.model_dump(mode="json")
    disabled = {"rewrite": config.rewrite_mode == "disabled", "evaluation": config.evaluation in {"rules", "generation"},
                "verification": not config.semantic_verification,
                "correction": config.failure_policy != "self_correction" or not config.max_corrections}
    async with provider_operation(db=db, fresh=True) as settings:
        for key in VARIABLES:
            if (key in ROLES) != (config.mode == "agents"):
                continue
            options = resolve_options(config, key)
            raw["nodes"][key] = options.model_dump(mode="json")
            try:
                validate_prompt(key, options.prompt)
            except ValueError as exc:
                errors.append(dict(field=f"nodes.{key}.prompt", code=str(exc)))
            if disabled.get(key):
                continue
            try:
                bindings[key] = await chat_binding(db, settings, key, options)
                params = bindings[key].get("parameters")
                if params:
                    raw["nodes"][key].update(thinking=params["thinking"] or "provider_default",
                                             reasoning_effort=params["reasoning_effort"] or "provider_default",
                                             temperature=params["temperature"])
            except ModelError as exc:
                code = safe_error(exc)
                errors.append(dict(field=f"nodes.{key}.{error_field(code)}", code=code))
        if config.rerank.enabled:
            try:
                selected = config.rerank.model_id or config.reranker_model_id
                if selected:
                    model = await directory.select_business(db, settings, "reranker", model_id=selected,
                                                            affected_operation="kb_binding")
                    if model.provider != "local" and (model.provider, model.model) != ("cloud", "Qwen/Qwen3-Reranker-8B"):
                        raise ModelError("RERANKER_PROVIDER_UNSUPPORTED")
                else:
                    info = await resolve_reranker_info(db)
                    if not info or not info.available or not info.admitted:
                        raise ModelError("RERANKER_REQUIRED")
                    model = info.admitted
                bindings["rerank"] = await binding(db, model)
            except ModelError as exc:
                errors.append(dict(field="rerank.model_id", code=safe_error(exc)))
        revision, policy = await retrieval_configuration.load(db)
        if config.retrieval.mode not in policy.modes:
            errors.append(dict(field="retrieval.mode", code="RETRIEVAL_MODE_DISABLED"))
        catalog = await load_embedding_profile_catalog(db)
        profiles = [p.public() for p in catalog.profiles
                    if not config.retrieval.profile_key or p.key == config.retrieval.profile_key]
        if not profiles:
            errors.append(dict(field="retrieval.profile_key", code="EMBEDDING_PROFILE_UNAVAILABLE"))
    return dict(valid=not errors, errors=errors, snapshot=dict(
        requested_generation=config.model_dump(mode="json", include={
            "chat_model_id", "nodes", "thinking", "reasoning_effort", "streaming"},
            exclude={"nodes": {"__all__": {"prompt"}}}),
        graph_version="s8.2" if config.mode == "agents" else CURRENT_GRAPH, config=raw,
        prompt_ids=PROMPT_IDS.copy(),
        bindings=bindings, retrieval_revision=revision,
        allowed_modes=list(policy.modes), embedding_profiles=profiles))


def safe_error(exc):
    return str(exc) if re.fullmatch("[A-Z0-9_]{1,80}", str(exc)) else "MODEL_UNAVAILABLE"

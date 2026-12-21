"""Chat protocol adaptation using the shared provider client and concurrency limits."""
import asyncio
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import logging
import re
import secrets
import time
from uuid import UUID, uuid4

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import ValidationError

from app.schemas.chat import (
    ChatResult, GenerationOptions, ImagePart, InvocationContext, Message, ReasoningState, ResponseFormat,
    Qwen35BOptions, TextPart, ToolCall, ToolDefinition,
)
from app.services.model_availability import verification_transport_digest
from app.services.model_registry import (
    Model, ModelError, _registry_slots, bearer_headers, fingerprint, model_http_client, post_model,
    check_dashscope_response, model_url, record_stream_usage,
)

LOGGER = logging.getLogger("app.model_probe")

FEATURES = frozenset({"tool_calling", "json_object", "json_schema", "reasoning", "streaming"})
DECLARED_FEATURE_STATES = frozenset({"declared", "verified", "failed"})
FEATURE_PARAMETERS = {"tool_calling": None, "json_object": "response_format",
                      "reasoning": "thinking", "streaming": "streaming"}

# Bump probe_version ONLY for features whose verification bar strengthened in F4.4
# so historical weaker verifications become 'stale' without resetting unaffected models.
FEATURE_PROBE_VERSIONS: dict[str, str | None] = {
    "tool_calling": "tool_calling_v2_roundtrip",
    "reasoning": "reasoning_v2_arithmetic",
    "streaming": "streaming_v2_incremental",
    "json_object": None,
}
FEATURE_PROBE_METHODS: dict[str, str] = {
    "tool_calling": "tool_calling_roundtrip_probe_v2",
    "reasoning": "reasoning_probe_v2",
    "streaming": "streaming_incremental_probe_v2",
    "json_object": "json_object_probe",
}
STREAMING_PROBE_WORDS = ("alpha", "beta", "gamma", "delta", "epsilon")
REASONING_PROBE_PROMPT = (
    "Calculate (17 * 3 - 19) / 4. Return only the final integer."
)
REASONING_PROBE_EXPECTED = "8"

_INVOCATIONS = deque(maxlen=2000)


@dataclass(frozen=True)
class AdapterProfile:
    """Explicit wire-protocol capabilities per Provider Adapter (never guess OpenAI extensions)."""

    name: str
    thinking_wire: str  # "chat_template_kwargs" | "enable_thinking" | "thinking_object"
    thinking_on_by_default: bool = False
    supports_stream_options: bool = False
    supports_reasoning_effort: bool = False
    requires_json_instruction: bool = False
    requires_reasoning_replay_with_tools: bool = False
    forbids_temperature_when_thinking: bool = False
    supports_auto_tool_choice: bool = True
    text_only_models: frozenset[str] = frozenset()


ADAPTER_PROFILES: dict[str, AdapterProfile] = {
    "llama_cpp": AdapterProfile(
        name="llama_cpp",
        thinking_wire="chat_template_kwargs",
        thinking_on_by_default=False,
        supports_stream_options=False,
        supports_reasoning_effort=False,
        requires_json_instruction=False,
        requires_reasoning_replay_with_tools=False,
        forbids_temperature_when_thinking=False,
        supports_auto_tool_choice=True,
    ),
    "openai_vision": AdapterProfile(
        name="openai_vision",
        thinking_wire="enable_thinking",
        thinking_on_by_default=False,
        supports_stream_options=True,
        supports_reasoning_effort=False,
        requires_json_instruction=False,
        requires_reasoning_replay_with_tools=False,
        forbids_temperature_when_thinking=False,
        supports_auto_tool_choice=True,
    ),
    "deepseek_chat": AdapterProfile(
        name="deepseek_chat",
        thinking_wire="thinking_object",
        thinking_on_by_default=True,
        supports_stream_options=True,
        supports_reasoning_effort=True,
        requires_json_instruction=True,
        requires_reasoning_replay_with_tools=True,
        forbids_temperature_when_thinking=True,
        supports_auto_tool_choice=True,
        text_only_models=frozenset({"deepseek-v4-pro"}),
    ),
}


def adapter_profile(adapter: str) -> AdapterProfile:
    profile = ADAPTER_PROFILES.get(adapter)
    if profile is None:
        raise ModelError("PROVIDER_ADAPTER_UNSUPPORTED")
    return profile


def supports_vision_input(model: Model) -> bool:
    """Check whether the registered model supports image input without hardcoding allowlists."""
    profile = adapter_profile(model.adapter)
    if model.model in profile.text_only_models:
        return False
    if model.purpose == "vlm_caption" and (model.metadata or {}).get("vision_removed"):
        return False
    modalities = (model.metadata or {}).get("input_modalities")
    if modalities is not None and "image" not in modalities:
        return False
    return True


def has_image_input(messages) -> bool:
    return any(isinstance(message.content, tuple) and
               any(isinstance(part, ImagePart) for part in message.content)
               for message in messages)


def chat_vision_admission_digest(model: Model) -> str:
    """In-memory binding to the exact resolved Chat model, not a verification record.

    Never persist or expose this digest. It is deliberately separate from
    task fingerprints and the existing managed-provider verification policy.
    """
    return fingerprint({
        "contract": "chat_vision_admission_v1", "registry_id": str(model.registry_id),
        "provider_revision": model.provider_revision, "transport": model.snapshot(),
        "credential": model.token.get_secret_value(), "metadata": model.metadata or {},
        "timeout_seconds": model.timeout_seconds,
    })


def admits_image_input(model: Model) -> bool:
    if not supports_vision_input(model):
        return False
    # The legacy Caption path also serves first-time image probes.
    if model.purpose == "vlm_caption":
        return True
    return bool(model.purpose == "chat" and model.registry_id is not None and
                model.vision_admission and
                model.vision_admission == chat_vision_admission_digest(model))


def _dashscope_35b(model):
    return (model.provider == "dashscope" and model.model == "qwen4-35b-a3b"
            and model.adapter == "openai_vision")


def reasoning_efforts(model: Model) -> list[str]:
    """Intersect the adapter's wire contract with registry restrictions."""
    profile = adapter_profile(model.adapter)
    meta = model.metadata or {}
    allowed = meta.get("generation_parameters")
    if allowed is not None and "reasoning_effort" not in allowed:
        return []
    qwen4 = (model.provider == "dashscope" and model.adapter == "openai_vision"
             and model.model in {"qwen4-max", "qwen4-35b-a3b"})
    if not (profile.supports_reasoning_effort or qwen4):
        return []
    levels = ("low", "high", "max")
    return [level for level in levels if level in meta.get("reasoning_efforts", levels)]


def should_disable_thinking_for_probe(model: Model, *, include_declared_feature: bool = True) -> bool:
    """Only send thinking-disable parameters when the provider and model actually support thinking."""
    profile = adapter_profile(model.adapter)
    metadata = model.metadata or {}
    parameters = metadata.get("generation_parameters")
    features = metadata.get("features") or {}
    if features.get("reasoning") == "unsupported":
        return False
    if parameters is not None and "thinking" not in parameters:
        return False
    if profile.thinking_on_by_default or _dashscope_35b(model):
        return True
    if parameters is not None and "thinking" in parameters:
        return True
    return include_declared_feature and features.get("reasoning") in {"declared", "verified"}


def _thinking_active(model: Model, options: GenerationOptions) -> bool:
    profile = adapter_profile(model.adapter)
    if options.thinking == "disabled":
        return False
    if options.thinking == "enabled":
        return True
    if not profile.thinking_on_by_default:
        return False
    metadata = model.metadata or {}
    if (metadata.get("features") or {}).get("reasoning") == "unsupported":
        return False
    parameters = metadata.get("generation_parameters")
    if parameters is not None and "thinking" not in parameters:
        return False
    return True


def temperature_conflicts(model: Model, options: GenerationOptions) -> bool:
    return adapter_profile(model.adapter).forbids_temperature_when_thinking and _thinking_active(model, options)


def apply_thinking_wire(payload: dict, adapter: str, thinking: str) -> None:
    profile = adapter_profile(adapter)
    if profile.thinking_wire == "thinking_object":
        payload["thinking"] = {"type": thinking}
    elif profile.thinking_wire == "chat_template_kwargs":
        payload["chat_template_kwargs"] = {"enable_thinking": thinking == "enabled"}
    else:
        payload["enable_thinking"] = thinking == "enabled"


def invocation_observations():
    return list(reversed(_INVOCATIONS))


def schema_validator(schema):
    # Local references are supported. Reject remote resolution and scope changes.
    pending = [schema]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"$id", "$dynamicRef", "$recursiveRef"} or (
                    key == "$ref" and (not isinstance(child, str) or not child.startswith("#"))
                ):
                    raise ModelError("JSON_SCHEMA_REFERENCE_UNSUPPORTED")
                pending.append(child)
        elif isinstance(value, list):
            pending.extend(value)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ModelError("JSON_SCHEMA_INVALID") from None
    return Draft202012Validator(schema)


def feature_probe_supported(purpose, adapter, metadata, feature):
    if purpose not in {"chat", "vlm_caption"} or adapter not in ADAPTER_PROFILES:
        return False
    parameters = metadata.get("generation_parameters")
    required = FEATURE_PARAMETERS.get(feature)
    return feature in FEATURE_PARAMETERS and (required is None or parameters is None or required in parameters)


def feature_verification_digest(model, feature, *, request_version=1):
    metadata = model.metadata or {}
    payload = {
        "transport": verification_transport_digest(model),
        "feature": feature,
        "model_revision": metadata.get("model_revision"),
        "supported": feature_probe_supported(model.purpose, model.adapter, metadata, feature),
        "probe_options": _feature_probe_options(model, feature, request_version=request_version),
        "reasoning_efforts": sorted(metadata.get("reasoning_efforts", ("low", "high", "max")))
        if feature == "reasoning" and model.adapter == "deepseek_chat" else None,
    }
    if request_version == 2:
        payload["request_contract_version"] = 2
        # Declaring an additional feature may add an explicit thinking-off
        # instruction to future probes; it is not a transport/config change.
        # Keep previously completed independent probes current in that case.
        if feature != "reasoning" and not adapter_profile(model.adapter).thinking_on_by_default:
            if metadata.get("generation_parameters") is None:
                payload["probe_options"].pop("thinking", None)
    probe_version = FEATURE_PROBE_VERSIONS.get(feature)
    if probe_version is not None:
        payload["probe_version"] = probe_version
    return fingerprint(payload)


def feature_states(model: Model, *, legacy_current=True):
    metadata = model.metadata or {}
    configured = metadata.get("features", {})
    results = metadata.get("feature_verification", {})
    states = {name: configured.get(name, "unknown") for name in sorted(FEATURES)}
    for name, state in states.items():
        if state not in {"verified", "failed"}:
            continue
        if name in results:
            version = results[name].get("request_contract_version", 1)
            current = (type(version) is int and version in (1, 2) and
                       results[name].get("digest") == feature_verification_digest(model, name, request_version=version))
        else:
            # Legacy rows without digest metadata cannot satisfy upgraded v2 feature probes.
            current = legacy_current and FEATURE_PROBE_VERSIONS.get(name) is None
        if not current:
            states[name] = "declared"
    return states


def validate_options(model: Model, options: GenerationOptions):
    if model.purpose not in {"chat", "vlm_caption"}:
        raise ModelError("MODEL_NOT_ALLOWED_FOR_PURPOSE")
    adapter_profile(model.adapter)  # Reject unknown adapters even when no options are set.
    metadata = model.metadata or {}
    budget = None
    if isinstance(options, Qwen35BOptions):
        if not _dashscope_35b(model):
            raise ModelError("MODEL_GENERATION_PARAMETER_UNSUPPORTED")
        budget = options.thinking_budget
    if _dashscope_35b(model):
        limit = 131072 if options.thinking == "disabled" else 262144
        if options.max_tokens and options.max_tokens > limit:
            raise ModelError("MODEL_MAX_TOKENS_EXCEEDED")
        if budget is not None:
            tier = "low" if budget <= 4096 else "high" if budget <= 131072 else "max"
            if tier not in metadata.get("reasoning_efforts", ("low", "high", "max")):
                raise ModelError("MODEL_REASONING_EFFORT_UNSUPPORTED")
    supported = metadata.get("generation_parameters")
    if supported is not None:
        requested = {key for key in ("temperature", "max_tokens", "timeout_seconds", "thinking", "reasoning_effort")
                     if getattr(options, key) is not None}
        if options.response_format.type != "text":
            requested.add("response_format")
        if options.streaming:
            requested.add("streaming")
        if budget is not None:
            requested.update(("thinking", "reasoning_effort"))
        if requested.difference(supported):
            raise ModelError("MODEL_GENERATION_PARAMETER_UNSUPPORTED")
    if options.max_tokens and options.max_tokens > metadata.get("max_output_tokens", 384000):
        raise ModelError("MODEL_MAX_TOKENS_EXCEEDED")
    if options.timeout_seconds and options.timeout_seconds > model.timeout_seconds:
        raise ModelError("MODEL_TIMEOUT_LIMIT_EXCEEDED")
    if options.reasoning_effort and options.reasoning_effort not in reasoning_efforts(model):
        raise ModelError("MODEL_REASONING_EFFORT_UNSUPPORTED")
    if options.temperature is not None and temperature_conflicts(model, options):
        raise ModelError("MODEL_THINKING_TEMPERATURE_UNSUPPORTED")
    states = feature_states(model)
    requested = {"streaming": options.streaming, "json_object": options.response_format.type != "text",
                 "reasoning": options.thinking == "enabled" or options.reasoning_effort is not None or budget is not None}
    for feature, used in requested.items():
        if used and states[feature] in {"unsupported", "failed"}:
            raise ModelError(f"MODEL_FEATURE_UNAVAILABLE_{feature.upper()}")
    if options.response_format.schema_ is not None:
        schema_validator(options.response_format.schema_)


def build_payload(model, messages, options, tools=(), tool_choice=None):
    validate_options(model, options)
    if not messages or len(messages) > 512:
        raise ModelError("CHAT_MESSAGES_INVALID")
    profile = adapter_profile(model.adapter)
    if model.purpose == "vlm_caption" and not supports_vision_input(model):
        raise ModelError("MODEL_VISION_UNSUPPORTED")
    if tools and feature_states(model)["tool_calling"] in {"unsupported", "failed"}:
        raise ModelError("MODEL_FEATURE_UNAVAILABLE_TOOL_CALLING")
    tool_names = {tool.name for tool in tools}
    if len(tool_names) != len(tools) or len(tool_names) > 128:
        raise ModelError("CHAT_TOOLS_INVALID")
    if tool_choice is not None and (
        not tools or (tool_choice not in {"auto", "none", "required"} and tool_choice not in tool_names)
    ):
        raise ModelError("CHAT_TOOL_CHOICE_INVALID")
    for tool in tools:
        schema_validator(tool.parameters)
    wire_messages = []
    pending_calls = set()
    saw_json_instruction = False
    for message in messages:
        wire = message.model_dump(mode="json", exclude={"reasoning", "tool_calls", "tool_call_id"})
        if isinstance(message.content, str) and message.role in {"user", "system"}:
            saw_json_instruction |= "json" in message.content.lower()
        if isinstance(message.content, tuple):
            for part in message.content:
                if isinstance(part, ImagePart) and not admits_image_input(model):
                    raise ModelError("MODEL_VISION_UNSUPPORTED")
        if message.role == "tool":
            if message.tool_call_id not in pending_calls:
                raise ModelError("CHAT_TOOL_RESULT_UNMATCHED")
            pending_calls.remove(message.tool_call_id)
            wire["tool_call_id"] = message.tool_call_id
        elif pending_calls:
            raise ModelError("CHAT_TOOL_RESULTS_REQUIRED")
        if message.tool_calls:
            pending_calls = {call.id for call in message.tool_calls}
            if len(pending_calls) != len(message.tool_calls):
                raise ModelError("CHAT_TOOL_CALL_ID_DUPLICATE")
            wire["tool_calls"] = [call.model_dump() for call in message.tool_calls]
        if message.reasoning is not None and profile.requires_reasoning_replay_with_tools and tools:
            if (message.reasoning.provider, message.reasoning.model) != (model.provider, model.model):
                raise ModelError("CHAT_REASONING_IDENTITY_MISMATCH")
            wire["reasoning_content"] = message.reasoning.content
        elif (profile.requires_reasoning_replay_with_tools and tools and message.role == "assistant"
              and _thinking_active(model, options)):
            raise ModelError("CHAT_REASONING_STATE_REQUIRED")
        wire_messages.append(wire)
    if pending_calls:
        raise ModelError("CHAT_TOOL_RESULTS_REQUIRED")

    payload = {"model": model.model, "messages": wire_messages, "stream": options.streaming}
    for key in ("temperature", "max_tokens", "reasoning_effort"):
        value = getattr(options, key)
        if value is not None:
            payload[key] = value
    if options.thinking is not None:
        apply_thinking_wire(payload, model.adapter, options.thinking)
    if isinstance(options, Qwen35BOptions) and options.thinking_budget is not None:
        payload["thinking_budget"] = options.thinking_budget
    if options.response_format.type != "text":
        if profile.requires_json_instruction and not saw_json_instruction:
            raise ModelError("CHAT_JSON_INSTRUCTION_REQUIRED")
        # JSON Schema is locally validated. The wire contract requests a JSON object.
        payload["response_format"] = {"type": "json_object"}
    if tools:
        payload["tools"] = [{"type": "function", "function": tool.model_dump()} for tool in tools]
    if tool_choice is not None:
        payload["tool_choice"] = ({"type": "function", "function": {"name": tool_choice}}
                                  if tool_choice in tool_names else tool_choice)
    if options.streaming and profile.supports_stream_options:
        payload["stream_options"] = {"include_usage": True}
    return payload


def _usage(data):
    if not isinstance(data, dict):
        return {}
    completion = data.get("completion_tokens_details")
    prompt = data.get("prompt_tokens_details")
    fields = {key: data.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens",
                                            "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")}
    if isinstance(completion, dict):
        fields["reasoning_tokens"] = completion.get("reasoning_tokens")
    if isinstance(prompt, dict) and fields["prompt_cache_hit_tokens"] is None:
        fields["prompt_cache_hit_tokens"] = prompt.get("cached_tokens")
    return {key: value for key, value in fields.items() if type(value) is int and value >= 0}


class JSONContentError(ModelError):
    """Keep the public gateway code independent of the safe parser diagnosis."""

    def __init__(self, code, **details):
        super().__init__("CHAT_JSON_OUTPUT_INVALID")
        self.completed = False
        self.recoverable = True
        self.diagnostic = dict(stage="gateway", code=code, **details)


def _decode_json(raw, error):
    def reject_constant(_value):
        raise ValueError

    try:
        return json.loads(raw, parse_constant=reject_constant)
    except (TypeError, ValueError, RecursionError) as exc:
        if error == "CHAT_JSON_OUTPUT_INVALID":
            position = exc.pos if isinstance(exc, json.JSONDecodeError) else None
            raise JSONContentError("JSON_SYNTAX_INVALID", position=position) from None
        raise ModelError(error) from None


def _json_object(raw, error):
    value = _decode_json(raw, error)
    if not isinstance(value, dict):
        if error == "CHAT_JSON_OUTPUT_INVALID":
            root = {list: "array", str: "string", bool: "boolean", type(None): "null"}.get(type(value), "number")
            raise JSONContentError("JSON_ROOT_NOT_OBJECT", root=root)
        raise ModelError(error)
    return value


def _p02_message(message, limit):
    """Wrap only a flat P02 array. Preserve the original JSON for strict parsing."""
    raw = message["content"]
    items = _decode_json(raw, "CHAT_JSON_OUTPUT_INVALID")
    # Match the retrieval query limit and the available slots in the query plan.
    if not isinstance(items, list) or not 1 <= len(items) <= limit or not all(
        isinstance(item, str) and item.strip() and len(item) <= 8000
        and "\x00" not in item and not re.search(r"[\ud800-\udfff]", item)
        for item in items
    ):
        # Array syntax was valid. Its members or cardinality violate the P02 compatibility contract.
        error = JSONContentError("JSON_ROOT_NOT_OBJECT", root="array")
        error.recoverable = False
        raise error
    return {**message, "content": '{"queries":' + raw + '}'}


def _result(model, message, finish, usage, provider_response_id, observation, options, tools):
    if not isinstance(message, dict) or not isinstance(finish, str) or not finish:
        raise ModelError("PROVIDER_RESPONSE_INVALID")
    if finish == "length" and (model.verify_once or options.response_format.type != "text"):
        raise ModelError("CHAT_OUTPUT_TRUNCATED")
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    if ((content is not None and not isinstance(content, str)) or
        (reasoning is not None and not isinstance(reasoning, str))):
        raise ModelError("PROVIDER_RESPONSE_INVALID")
    wire_calls = message.get("tool_calls")
    if wire_calls is None:
        wire_calls = []
    if not isinstance(wire_calls, list):
        raise ModelError("PROVIDER_RESPONSE_INVALID")
    try:
        parsed_calls = []
        for call in wire_calls:
            # Some providers include a position even in completed tool calls.
            # Keep wire metadata out of the canonical call and assistant replay.
            if isinstance(call, dict) and type(call.get("index")) is int and call["index"] >= 0:
                call = {key: value for key, value in call.items() if key != "index"}
            parsed_calls.append(ToolCall.model_validate(call))
        calls = tuple(parsed_calls)
        state = ReasoningState(provider=model.provider, model=model.model, content=reasoning) if (
            reasoning is not None and not model.verify_once) else None
    except (TypeError, ValidationError):
        raise ModelError("PROVIDER_RESPONSE_INVALID") from None
    if not calls and not (content and content.strip()):
        if finish == "length":
            raise ModelError("CHAT_OUTPUT_TRUNCATED")
        raise ModelError("CHAT_OUTPUT_EMPTY")
    if len({call.id for call in calls}) != len(calls):
        raise ModelError("PROVIDER_TOOL_CALL_DUPLICATE")
    definitions = {tool.name: tool for tool in tools}
    for call in calls:
        if call.function.name not in definitions:
            raise ModelError("PROVIDER_TOOL_CALL_UNKNOWN")
        args = _json_object(call.function.arguments, "PROVIDER_TOOL_ARGUMENTS_INVALID")
        if not schema_validator(definitions[call.function.name].parameters).is_valid(args):
            raise ModelError("PROVIDER_TOOL_ARGUMENTS_INVALID")
    if options.response_format.type != "text" and (content or not calls):
        document = _json_object(content, "CHAT_JSON_OUTPUT_INVALID")
        if options.response_format.schema_ is not None and not schema_validator(options.response_format.schema_).is_valid(document):
            raise ModelError("CHAT_JSON_SCHEMA_MISMATCH")
    return ChatResult(content=content, reasoning=state, tool_calls=calls, finish_reason=finish, usage=_usage(usage),
                      provider_id=model.provider, model=model.model, model_id=model.registry_id,
                      request_id=observation["request_id"],
                      invocation_id=observation["invocation_id"],
                      latency_ms=round((time.perf_counter() - observation["started"]) * 1000, 2),
                      provider_response_id=provider_response_id if isinstance(provider_response_id, str) else None)


def _start(model, context, *, feature: str | None = None):
    return {**context.model_dump(), "request_id": context.request_id or uuid4(),
            "invocation_id": context.invocation_id or uuid4(), "model_id": model.registry_id, "provider_id": model.provider,
            "model": model.model, "capability": model.purpose, "feature": feature, "verification": model.verify_once,
            "started_at": datetime.now(timezone.utc), "started": time.perf_counter()}


def _record(observation, result, error):
    started = observation.pop("started")
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    status = "success" if result else "cancelled" if error == "CHAT_CANCELLED" else "failed"
    entry = {
        **observation,
        "completed_at": datetime.now(timezone.utc),
        "latency_ms": latency_ms,
        "status": status,
        "error_code": error,
        "finish_reason": result.finish_reason if result else None,
        "usage": result.usage if result else {},
    }
    _INVOCATIONS.append(entry)
    if entry.get("verification"):
        LOGGER.info(
            "model_probe_call %s",
            json.dumps(
                {
                    "provider_id": entry["provider_id"],
                    "model_id": str(entry["model_id"]) if entry.get("model_id") else None,
                    "model": entry["model"],
                    "capability": entry["capability"],
                    "feature": entry.get("feature"),
                    "binding_key": entry.get("binding_key"),
                    "request_id": str(entry["request_id"]),
                    "invocation_id": str(entry["invocation_id"]),
                    "trace_id": entry.get("trace_id"),
                    "status": status,
                    "latency_ms": latency_ms,
                    "usage": entry["usage"],
                    "error_code": error,
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )


def _record_probe_telemetry(telemetry: dict | None, *, requests: int = 0, usage: dict | None = None,
                            extra: dict | None = None) -> None:
    if telemetry is None:
        return
    if requests:
        telemetry["request_count"] = int(telemetry.get("request_count", 0)) + requests
    if usage:
        merged = dict(telemetry.get("usage") or {})
        for key, value in usage.items():
            if type(value) is int and value >= 0:
                merged[key] = merged.get(key, 0) + value
        telemetry["usage"] = merged
    if extra:
        telemetry.update(extra)


def _safe_uuid(value):
    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


def _check_workflow_payload(context, messages, options, model, payload):
    """Verify the final JSON projection without logging prompt text, credentials or reasoning."""
    if context.graph_key != "workflow":
        return
    expected = {}
    if options.thinking is not None:
        apply_thinking_wire(expected, model.adapter, options.thinking)
    effort = getattr(options, "reasoning_effort", None)
    if effort is not None:
        expected["reasoning_effort"] = effort
    keys = ("thinking", "enable_thinking", "chat_template_kwargs", "reasoning_effort")
    actual = {key: payload[key] for key in keys if key in payload}
    if ([(m.role, m.content) for m in messages] != [(m["role"], m["content"]) for m in payload["messages"]]
            or actual != expected):
        raise ModelError("WORKFLOW_PAYLOAD_MISMATCH")
    logging.getLogger("uvicorn.error").info(
        "workflow_payload execution=%s messages_match=true thinking=%s",
        _safe_uuid(context.node_execution_id), expected or "default")


def _structured_observation(context, model, payload, message, finish, failure, *, p02_array=False):
    """Project only trusted metadata. Provider text and arbitrary finish values stay local."""
    if context.graph_key != "workflow" or "response_format" not in payload:
        return
    content = message.get("content") if isinstance(message, dict) else None
    node = context.node_key
    details = dict(
        provider_request="success", stage="gateway",
        run=_safe_uuid(context.run_id), execution=_safe_uuid(context.node_execution_id),
        model_id=_safe_uuid(model.registry_id),
        node=node if node in ("intent", "rewrite", "evaluation", "verification") else None,
        response_format=payload["response_format"]["type"],
        response_chars=len(content) if isinstance(content, str) else None,
        finish_reason=finish if finish in ("stop", "length", "content_filter", "tool_calls") else None,
    )
    if failure is None:
        details.update(code="JSON_OBJECT_VALID", root="object")
    elif isinstance(failure, JSONContentError):
        details.update(failure.diagnostic)
    else:
        details.update(code="GATEWAY_REJECTED")
    if p02_array:
        details.update(normalization_code="P02_QUERY_ARRAY", normalization_result="rejected" if failure else "wrapped")
        if failure is None:
            details.update(root="array", normalized_root="object")
    logging.getLogger("uvicorn.error").log(
        logging.WARNING if failure else logging.INFO, "structured_output %s", json.dumps(details))


async def invoke_chat(model, messages, options=GenerationOptions(), context=InvocationContext(), *, tools=(), tool_choice=None,
                      verify_reasoning=False, _feature: str | None = None, _capture_ephemeral_reasoning: list | None = None,
                      _p02_query_limit: int | None = None):
    if options.streaming:
        raise ModelError("CHAT_USE_STREAM")
    payload = build_payload(model, messages, options, tools, tool_choice)
    _check_workflow_payload(context, messages, options, model, payload)
    observation = _start(model, context, feature=_feature)
    result = None
    error = None
    try:
        from app.services.model_calls import call_context
        with call_context(agent_node_id=context.node_execution_id or context.node_key):
            data = await post_model(replace(model, max_retries=0), "chat/completions", payload,
                                    options.timeout_seconds or model.timeout_seconds)
        try:
            choice = data["choices"][0]
            msg = choice["message"]
            finish = choice["finish_reason"]
            refused = isinstance(msg, dict) and (msg.get("refusal") or msg.get("function_call"))
            if ((context.graph_key == "workflow" and finish == "content_filter")
                    or (context.graph_key in ("workflow", "document_ai") and refused)):
                raise ModelError("CHAT_OUTPUT_REFUSED")
            p02_array = (
                context.graph_key == "workflow" and context.node_key == "rewrite"
                and type(_p02_query_limit) is int and 1 <= _p02_query_limit <= 3
                and options.response_format.type == "json_object" and not tools
                and finish == "stop" and isinstance(msg, dict) and not msg.get("tool_calls")
                and isinstance(msg.get("content"), str) and msg["content"].lstrip(" \t\r\n").startswith("[")
            )
            try:
                checked = _p02_message(msg, _p02_query_limit) if p02_array else msg
                result = _result(model, checked, finish, data.get("usage"),
                                 data.get("id"), observation, options, tools)
            except ModelError as exc:
                if isinstance(exc, JSONContentError):
                    # Only this non-streaming response boundary can attest completion.
                    exc.completed = (finish == "stop" and isinstance(msg, dict) and not tools
                                     and not msg.get("tool_calls") and not msg.get("function_call")
                                     and not msg.get("refusal") and isinstance(msg.get("content"), str)
                                     and bool(msg["content"].strip()))
                _structured_observation(context, model, payload, msg, finish, exc, p02_array=p02_array)
                raise
            _structured_observation(context, model, payload, msg, finish, None, p02_array=p02_array)
            if _capture_ephemeral_reasoning is not None and isinstance(msg.get("reasoning_content"), str):
                _capture_ephemeral_reasoning.append(msg["reasoning_content"])
            if verify_reasoning:
                if finish == "length":
                    result = None
                    raise ModelError("CHAT_OUTPUT_TRUNCATED")
                if not (result.usage.get("reasoning_tokens", 0) or
                        (msg.get("reasoning_content") or "").strip()):
                    result = None
                    raise ModelError("MODEL_REASONING_PROBE_FAILED")
        except (IndexError, KeyError, TypeError):
            raise ModelError("PROVIDER_RESPONSE_INVALID") from None
        return result
    except asyncio.CancelledError:
        error = "CHAT_CANCELLED"
        raise
    except ModelError as exc:
        error = str(exc)
        raise
    finally:
        _record(observation, result, error or (None if result else "CHAT_INTERNAL_ERROR"))


def vision_probe_options(model: Model, *, request_version=1) -> GenerationOptions:
    """Single source of truth for options used by the image probe."""
    profile = adapter_profile(model.adapter)
    if not supports_vision_input(model):
        raise ModelError("MODEL_VISION_UNSUPPORTED")
    metadata = model.metadata or {}
    parameters = metadata.get("generation_parameters")
    max_tokens = min(256 if request_version == 2 else 96, metadata.get("max_output_tokens", 384000))
    thinking = "disabled" if should_disable_thinking_for_probe(model) else None
    allow_temperature = (
        (parameters is None or "temperature" in parameters)
        and not (profile.forbids_temperature_when_thinking and thinking != "disabled")
    )
    return GenerationOptions(
        max_tokens=max_tokens if (parameters is None or "max_tokens" in parameters) else None,
        temperature=0.0 if allow_temperature else None,
        thinking=thinking,
    )


def vision_request_digest(model: Model, *, request_version=1) -> str:
    """Versioned fingerprint of the image probe's actual request configuration.

    No image bytes, prompt, token or reasoning text are persisted. The existing
    base/transport digest and historical snapshots retain their old contracts.
    """
    if not supports_vision_input(model):
        return fingerprint({"version": f"vision_request_v{request_version}", "transport": verification_transport_digest(model),
                            "model_revision": (model.metadata or {}).get("model_revision"),
                            "vision_supported": False, "timeout_seconds": min(300, model.timeout_seconds)})
    options = vision_probe_options(model, request_version=request_version)
    wire = {key: getattr(options, key) for key in ("max_tokens", "temperature")
            if getattr(options, key) is not None}
    if options.thinking is not None:
        apply_thinking_wire(wire, model.adapter, options.thinking)
    return fingerprint({"version": f"vision_request_v{request_version}", "transport": verification_transport_digest(model),
                        "model_revision": (model.metadata or {}).get("model_revision"),
                        "wire_options": wire, "timeout_seconds": min(300, model.timeout_seconds)})


async def invoke_vlm_probe(model: Model, prompt: str, image_url: str, *, request_id: UUID | None = None,
                           telemetry: dict | None = None) -> tuple[str, str | None, dict]:
    """Execute one explicit multimodal VLM probe through the unified adapter profile."""
    options = vision_probe_options(model, request_version=2)
    messages = [
        Message(
            role="user",
            content=(
                TextPart(type="text", text=prompt),
                ImagePart(type="image_url", image_url={"url": image_url}),
            ),
        )
    ]
    payload = build_payload(model, messages, options)
    ctx = InvocationContext(
        request_id=request_id,
        trace_id=f"verify:{request_id}" if request_id else None,
        binding_key="vlm_probe",
    )
    observation = _start(model, ctx)
    result_obj = None
    error = None
    try:
        _record_probe_telemetry(telemetry, requests=1, extra={"probe_version": "vlm_caption_v2", "request_contract_version": 2})
        data = await post_model(replace(model, verify_once=True, max_retries=0), "chat/completions", payload,
                                model.timeout_seconds)
        usage = _usage(data.get("usage"))
        _record_probe_telemetry(telemetry, usage=usage)
        try:
            choice = data["choices"][0]
            msg = choice["message"]
            finish = choice.get("finish_reason")
            content = msg.get("content")
            if finish == "length":
                raise ModelError("CHAT_OUTPUT_TRUNCATED")
            if not isinstance(content, str):
                raise TypeError("content is not str")
        except (AttributeError, KeyError, IndexError, TypeError):
            raise ModelError("VISION_RESPONSE_INVALID") from None
        if not content.strip():
            raise ModelError("CHAT_OUTPUT_EMPTY")
        result_obj = ChatResult(
            content=content,
            reasoning=None,
            tool_calls=(),
            finish_reason=finish if isinstance(finish, str) and finish else "stop",
            usage=usage,
            provider_id=model.provider,
            model=model.model,
            model_id=model.registry_id,
            request_id=observation["request_id"],
            invocation_id=observation["invocation_id"],
            latency_ms=round((time.perf_counter() - observation["started"]) * 1000, 2),
            provider_response_id=data.get("id") if isinstance(data.get("id"), str) else None,
        )
        return content, finish, usage
    except asyncio.CancelledError:
        error = "CHAT_CANCELLED"
        raise
    except ModelError as exc:
        error = str(exc)
        raise
    finally:
        _record(observation, result_obj, error or (None if result_obj else "CHAT_INTERNAL_ERROR"))


async def _sse_data(response):
    data = []
    size = 0
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
                size = 0
        elif line.startswith("data:"):
            size += len(line)
            if size > 2_000_000:
                raise ModelError("CHAT_STREAM_EVENT_TOO_LARGE")
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


def _merge_tool_delta(tools, fragments):
    for fragment in fragments:
        if not isinstance(fragment, dict) or type(fragment.get("index")) is not int or not 0 <= fragment["index"] < 128:
            raise ModelError("CHAT_STREAM_TOOL_INVALID")
        tool = tools.setdefault(fragment["index"], {"function": {"name": "", "arguments": ""}})
        for name in ("id", "type"):
            if name in fragment:
                tool[name] = fragment[name]
        function = fragment.get("function") or {}
        for name in ("name", "arguments"):
            if name in function:
                tool["function"][name] += function[name]


async def stream_chat(model, messages, options=GenerationOptions(streaming=True), context=InvocationContext(), *,
                      tools=(), tool_choice=None, _feature: str | None = None):
    options = options.model_copy(update={"streaming": True})
    payload = build_payload(model, messages, options, tools, tool_choice)
    _check_workflow_payload(context, messages, options, model, payload)
    observation = _start(model, context, feature=_feature)
    result = None
    error = None
    timeout = options.timeout_seconds or model.timeout_seconds
    content, reasoning, calls = [], [], {}
    usage = finish = provider_response_id = ttft_ms = None
    sent = False
    done = False
    total_size = 0
    try:
        slots = _registry_slots(asyncio.get_running_loop(), model.provider, model.slots)
        async with asyncio.timeout(timeout), slots, model_http_client() as client:
            request = httpx.Request("POST", model_url(model, "chat/completions"), json=payload,
                                    headers=bearer_headers(model.token.get_secret_value()),
                                    extensions={"timeout": httpx.Timeout(timeout).as_dict()})
            from app.services.model_egress import require_target
            require_target(model.provider, model.endpoint)
            sent = True
            response = await client.send(request, stream=True)
            try:
                if response.status_code != 200:
                    raise ModelError(f"PROVIDER_HTTP_{response.status_code}")
                if "text/event-stream" not in response.headers.get("content-type", "").lower():
                    raise ModelError("CHAT_STREAM_CONTENT_TYPE_INVALID")
                async for raw in _sse_data(response):
                    if raw == "[DONE]":
                        done = True
                        break
                    total_size += len(raw)
                    if total_size > 12_000_000:
                        raise ModelError("CHAT_STREAM_TOO_LARGE")
                    chunk = _json_object(raw, "CHAT_STREAM_EVENT_INVALID")
                    if model.provider == "dashscope":
                        check_dashscope_response(chunk)
                    if chunk.get("error"):
                        raise ModelError("CHAT_STREAM_PROVIDER_ERROR")
                    provider_response_id = provider_response_id or chunk.get("id")
                    if chunk.get("usage") is not None:
                        usage = chunk["usage"]
                        yield {"type": "usage", "usage": _usage(usage)}
                    for choice in chunk.get("choices", []):
                        if choice.get("index", 0) != 0:
                            raise ModelError("CHAT_STREAM_CHOICE_INVALID")
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta") or {}
                        for key, parts in (("content", content), ("reasoning_content", reasoning)):
                            if model.verify_once and key == "reasoning_content":
                                continue
                            value = delta.get(key)
                            if value is not None:
                                if not isinstance(value, str):
                                    raise ModelError("CHAT_STREAM_EVENT_INVALID")
                                if key == "content" and value and ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - observation["started"]) * 1000)
                                parts.append(value)
                                yield {"type": key, "delta": value}
                        if delta.get("tool_calls"):
                            _merge_tool_delta(calls, delta["tool_calls"])
                            yield {"type": "tool_calls", "delta": delta["tool_calls"]}
            finally:
                await response.aclose()
                client.cookies.clear()
        if not done or not finish:
            raise ModelError("CHAT_STREAM_INCOMPLETE")
        message = {"content": "".join(content) or None, "reasoning_content": "".join(reasoning) if reasoning else None,
                   "tool_calls": [calls[key] for key in sorted(calls)]}
        result = _result(model, message, finish, usage, provider_response_id, observation, options, tools)
        yield {"type": "completed", "result": result}
    except (asyncio.CancelledError, GeneratorExit):
        error = "CHAT_CANCELLED"
        raise
    except (TimeoutError, httpx.TimeoutException):
        error = "PROVIDER_TIMEOUT"
        raise ModelError(error) from None
    except httpx.RequestError:
        error = "PROVIDER_UNREACHABLE"
        raise ModelError(error) from None
    except (AttributeError, TypeError, ValueError) as exc:
        error = str(exc) if isinstance(exc, ModelError) else "CHAT_STREAM_EVENT_INVALID"
        raise ModelError(error) from None
    finally:
        elapsed_ms = (time.perf_counter() - observation["started"]) * 1000
        usage_status = (
            "success" if result
            else "cancelled" if error == "CHAT_CANCELLED"
            else "timeout" if error == "PROVIDER_TIMEOUT"
            else "failed"
        )
        if sent:
            from app.services.model_attempt import model_fields, token_fields, record_call_async
            await record_call_async(**model_fields(model), latency_ms=elapsed_ms, success=bool(result),
                                    called_at=observation["started_at"],
                                    error_code=None if result else "PROVIDER_STREAM_FAILED",
                                    agent_node_id=context.node_execution_id or context.node_key,
                                    ttft_ms=ttft_ms, **token_fields(result.usage if result else usage))
        record_stream_usage(model, status=usage_status, elapsed_ms=elapsed_ms, usage=result.usage if result else None)
        _record(observation, result, error or (None if result else "CHAT_INTERNAL_ERROR"))


def probe_temperature(model, thinking):
    """Temperature is optional and never sent for active DeepSeek Thinking."""
    metadata = model.metadata or {}
    parameters = metadata.get("generation_parameters")
    if parameters is not None and "temperature" not in parameters:
        return None
    profile = adapter_profile(model.adapter)
    if profile.forbids_temperature_when_thinking and _thinking_active(model, GenerationOptions(thinking=thinking)):
        return None
    return 0.0


def _feature_probe_options(model, feature, *, request_version=1):
    """Version 1 is retained exactly for historical evidence validation only.

    Version 2 changes sampling and budgets, not the success criteria.
    """
    metadata = model.metadata or {}
    parameters = metadata.get("generation_parameters")
    profile = adapter_profile(model.adapter)
    limits = ({"streaming": 128, "reasoning": 1024, "tool_calling": 512, "json_object": 256}
              if request_version == 2 else
              {"streaming": 96, "reasoning": 512, "tool_calling": 256, "json_object": 128})
    options = {}
    if feature in limits and (parameters is None or "max_tokens" in parameters):
        options["max_tokens"] = min(limits[feature], metadata.get("max_output_tokens", 384000))
    if feature == "reasoning":
        options["thinking"] = "enabled"
    elif request_version == 2:
        if should_disable_thinking_for_probe(model):
            options["thinking"] = "disabled"
    elif (profile.thinking_on_by_default
          and (metadata.get("features") or {}).get("reasoning") != "unsupported"
          and (parameters is None or "thinking" in parameters)):
        options["thinking"] = "disabled"
    if request_version == 2:
        temperature = probe_temperature(model, options.get("thinking"))
        if temperature is not None:
            options["temperature"] = temperature
    return options


async def verify_feature(model, feature, *, request_id: UUID | None = None, telemetry: dict | None = None):
    metadata = dict(model.metadata or {})
    if (not feature_probe_supported(model.purpose, model.adapter, metadata, feature) or
        feature_states(model)[feature] not in DECLARED_FEATURE_STATES):
        raise ModelError("MODEL_FEATURE_PROBE_UNSUPPORTED")
    metadata["features"] = {**metadata.get("features", {}), feature: "declared"}
    model = replace(model, verify_once=True, metadata=metadata)
    options = _feature_probe_options(model, feature, request_version=2)
    trace_id = f"verify:{request_id}" if request_id else None
    probe_version = FEATURE_PROBE_VERSIONS.get(feature) or f"{feature}_v1"
    _record_probe_telemetry(telemetry, extra={"probe_version": probe_version, "feature": feature, "request_contract_version": 2})

    if feature == "streaming":
        prompt = "List the words alpha, beta, gamma, delta, epsilon separated by spaces."
        message = Message(role="user", content=prompt)
        ctx = InvocationContext(request_id=request_id, trace_id=trace_id, binding_key="streaming_probe")
        content_chunks = 0
        final_result = None
        _record_probe_telemetry(telemetry, requests=1)
        async with aclosing(
            stream_chat(model, [message], GenerationOptions(**options), ctx, _feature="streaming")
        ) as events:
            async for event in events:
                if event["type"] == "content" and event["delta"]:
                    content_chunks += 1
                elif event["type"] == "completed":
                    final_result = event["result"]
        if final_result is None:
            raise ModelError("MODEL_STREAMING_PROBE_FAILED")
        _record_probe_telemetry(telemetry, usage=final_result.usage, extra={"incremental_chunks": content_chunks})
        if final_result.finish_reason == "length":
            raise ModelError("CHAT_OUTPUT_TRUNCATED")
        lowered = (final_result.content or "").lower()
        if not all(re.search(rf"\b{word}\b", lowered) for word in STREAMING_PROBE_WORDS):
            raise ModelError("MODEL_STREAMING_PROBE_FAILED")
        if content_chunks < 2:
            raise ModelError("MODEL_STREAMING_SINGLE_CHUNK_INSUFFICIENT")
        return

    if feature == "reasoning":
        message = Message(role="user", content=REASONING_PROBE_PROMPT)
        ctx = InvocationContext(request_id=request_id, trace_id=trace_id, binding_key="reasoning_probe")
        _record_probe_telemetry(telemetry, requests=1)
        result = await invoke_chat(
            model, [message], GenerationOptions(**options), ctx, verify_reasoning=True, _feature="reasoning"
        )
        _record_probe_telemetry(telemetry, usage=result.usage)
        if not result.content or not re.search(rf"\b{REASONING_PROBE_EXPECTED}\b", result.content):
            raise ModelError("MODEL_REASONING_ANSWER_MISMATCH")
        return

    if feature == "tool_calling":
        profile = adapter_profile(model.adapter)
        probe_key = f"key-{secrets.token_hex(3)}"
        tool = ToolDefinition(
            name="lookup_probe_token",
            description="Return the verification token for a given probe key. Call this tool to obtain the token.",
            parameters={
                "type": "object",
                "properties": {"probe_key": {"type": "string", "const": probe_key}},
                "required": ["probe_key"],
                "additionalProperties": False,
            },
        )
        user_message = Message(
            role="user",
            content=(
                f"Call the lookup_probe_token tool with probe_key '{probe_key}' "
                "to retrieve the verification token, then reply with that token."
            ),
        )
        tool_choice = "auto" if profile.supports_auto_tool_choice else tool.name
        _record_probe_telemetry(telemetry, requests=1, extra={"tool_choice_mode": tool_choice})
        ephemeral_reasoning: list[str] = []
        turn1_ctx = InvocationContext(request_id=request_id, trace_id=trace_id, binding_key="turn_1", attempt=1)
        turn1 = await invoke_chat(
            model,
            [user_message],
            GenerationOptions(**options),
            turn1_ctx,
            tools=(tool,),
            tool_choice=tool_choice,
            _feature="tool_calling",
            _capture_ephemeral_reasoning=ephemeral_reasoning if profile.requires_reasoning_replay_with_tools else None,
        )
        _record_probe_telemetry(telemetry, usage=turn1.usage)
        if turn1.finish_reason == "length":
            raise ModelError("CHAT_OUTPUT_TRUNCATED")
        if turn1.finish_reason != "tool_calls" or len(turn1.tool_calls) != 1:
            raise ModelError("MODEL_TOOL_PROBE_FAILED")

        # Side-effect-free controlled local execution producing an unpredictable nonce.
        call = turn1.tool_calls[0]
        nonce = f"tok-{secrets.token_hex(4)}"
        tool_result = json.dumps({"probe_key": probe_key, "token": nonce}, separators=(",", ":"))
        turn1_reasoning = (
            ReasoningState(provider=model.provider, model=model.model, content=ephemeral_reasoning[0])
            if ephemeral_reasoning
            else None
        )
        history = [
            user_message,
            Message(role="assistant", content=turn1.content, reasoning=turn1_reasoning, tool_calls=turn1.tool_calls),
            Message(role="tool", content=tool_result, tool_call_id=call.id),
        ]
        # Hard ceiling: at most 2 model requests total; never enter a 3rd turn.
        _record_probe_telemetry(telemetry, requests=1)
        turn2_ctx = InvocationContext(request_id=request_id, trace_id=trace_id, binding_key="turn_2", attempt=2)
        turn2 = await invoke_chat(
            model,
            history,
            GenerationOptions(**options),
            turn2_ctx,
            tools=(tool,),
            tool_choice="auto",
            _feature="tool_calling",
        )
        _record_probe_telemetry(telemetry, usage=turn2.usage)
        if turn2.finish_reason == "length":
            raise ModelError("CHAT_OUTPUT_TRUNCATED")
        if turn2.tool_calls or not turn2.content or nonce not in turn2.content:
            raise ModelError("MODEL_TOOL_ROUNDTRIP_FAILED")
        return

    # JSON Object probe (wire response_format + prompt + local JSON object & value validation).
    message = Message(role="user", content='Return only this JSON object: {"value":7}.')
    ctx = InvocationContext(request_id=request_id, trace_id=trace_id, binding_key="json_object_probe")
    _record_probe_telemetry(telemetry, requests=1)
    result = await invoke_chat(
        model,
        [message],
        GenerationOptions(**options, response_format=ResponseFormat(type="json_object")),
        ctx,
        _feature="json_object",
    )
    _record_probe_telemetry(telemetry, usage=result.usage)
    if json.loads(result.content).get("value") != 7:
        raise ModelError("MODEL_JSON_PROBE_FAILED")

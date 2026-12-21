"""Workflow generation settings through the real adapters with offline provider doubles."""
import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app.schemas.chat import GenerationOptions, InvocationContext, Message
from app.schemas.workflow import Snapshot, WorkflowConfig
from app.services import chat_gateway as gateway
from app.services.model_attempt import token_fields
from app.services.model_registry import Model, ModelError
from app.services.workflow import configuration as cfg


def registered(provider="deepseek", **metadata):
    name, adapter = {
        "deepseek": ("deepseek-flash", "deepseek_chat"),
        "dashscope": ("qwen4-35b-a3b", "openai_vision"),
        "cloud": ("Qwen/Qwen3.8-27B", "openai_vision"),
    }[provider]
    metadata.setdefault("features", dict.fromkeys(("reasoning", "json_object", "streaming"), "verified"))
    url = ("https://offline-fixture.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
           if provider == "dashscope" else "https://fixture.invalid/v1")
    model = Model(provider, name, "chat", adapter, url, SecretStr("fixture-only"),
                  metadata=metadata, registry_id=uuid4(), timeout_seconds=81)
    metadata["feature_verification"] = {
        key: dict(digest=gateway.feature_verification_digest(model, key, request_version=2),
                  request_contract_version=2) for key in metadata["features"]
    }
    return model


@pytest.fixture
def registry(monkeypatch):
    models = {provider: registered(provider) for provider in ("cloud", "dashscope", "deepseek")}
    default = models["deepseek"]

    async def select(*args, model_id, **kwargs):
        return next(m for m in models.values() if m.registry_id == model_id)

    profile = SimpleNamespace(key="test", public=lambda: {"profile_key": "test"})
    monkeypatch.setattr(cfg, "provider_operation", lambda **kwargs: nullcontext(None))
    monkeypatch.setattr(cfg, "resolve_global_default_chat", AsyncMock(return_value=default))
    monkeypatch.setattr(cfg.directory, "select_business", select)
    monkeypatch.setattr(cfg.directory, "get_model", AsyncMock(return_value=dict(
        enabled=True, visible=True, attempt_id=None, verification_status="verified", identity_id=uuid4())))
    monkeypatch.setattr(cfg.directory, "identity_row", AsyncMock(return_value=dict(enabled=True, visible=True)))
    monkeypatch.setattr(cfg, "load_embedding_profile_catalog", AsyncMock(return_value=SimpleNamespace(profiles=[profile])))
    monkeypatch.setattr(cfg.retrieval_configuration, "load", AsyncMock(return_value=(1, SimpleNamespace(modes=["hybrid"]))))
    return models


async def check(**draft):
    return await cfg.preflight(None, WorkflowConfig(rerank={"enabled": False}, **draft))


@pytest.mark.asyncio
async def test_legacy_strict_rag_and_history(registry):
    result = await check(strategy="strict_rag")
    assert result["valid"], result["errors"]
    raw = result["snapshot"]
    assert len(raw["bindings"]) == 8
    for slot, binding in raw["bindings"].items():
        p = binding["parameters"]
        assert p["thinking"] == (None if slot in ("direct", "system") else "disabled")
        assert p["reasoning_effort"] is None
        assert p["temperature"] == cfg.DEFAULTS.get(cfg.INHERITS.get(slot, slot), (None,))[0]
        assert p["streaming"] == (slot not in cfg.STRUCTURED)
        assert (p["response_format"]["type"] == "json_object") == (slot in cfg.STRUCTURED)
        del binding["generation_capabilities"]
    del raw["requested_generation"]
    for layer in [raw["config"], *raw["config"]["nodes"].values()]:
        del layer["thinking"], layer["reasoning_effort"]
    old = Snapshot(**raw, scheme_name=None, row_version=None)
    assert old.requested_generation is None and old.config.thinking == "inherit"
    assert old.bindings["generation"]["parameters"]["thinking"] == "disabled"


@pytest.mark.asyncio
async def test_per_field_override_and_provider_default(registry):
    qwen = registry["dashscope"]
    result = await check(thinking="enabled", reasoning_effort="high", nodes={
        "generation": dict(model_id=qwen.registry_id, reasoning_effort="low", prompt="custom", max_tokens=901),
        "correction": dict(thinking="inherit", prompt="independent"),
        "direct": dict(thinking="disabled", reasoning_effort="provider_default"),
        "system": dict(max_tokens=600),
        "rewrite": dict(thinking="provider_default", reasoning_effort="provider_default"),
    })
    assert result["valid"], result["errors"]
    raw = result["snapshot"]
    assert "fixture-only" not in json.dumps(raw)
    b = raw["bindings"]
    assert b["intent"]["parameters"]["reasoning_effort"] == "high"
    assert b["verification"]["parameters"]["temperature"] is None
    assert b["generation"]["parameters"] == b["correction"]["parameters"]
    assert b["correction"]["parameters"]["reasoning_effort"] == "low"
    assert b["correction"]["parameters"]["temperature"] == 0.3
    assert b["correction"]["registry_id"] == str(qwen.registry_id)
    assert b["correction"]["generation_capabilities"]["features"]["reasoning"] == "verified"
    assert raw["config"]["nodes"]["correction"]["prompt"] == "independent"
    assert raw["requested_generation"]["nodes"]["correction"]["thinking"] == "inherit"
    assert b["system"]["parameters"]["thinking"] == "disabled"
    assert b["system"]["parameters"]["max_tokens"] == 600
    assert b["system"]["parameters"]["reasoning_effort"] is None
    options = GenerationOptions.model_validate(b["rewrite"]["parameters"])
    wire = gateway.build_payload(registry["deepseek"], [Message(role="user", content="JSON")], options)
    assert not {"temperature", "thinking", "enable_thinking", "reasoning_effort"}.intersection(wire)


@pytest.mark.asyncio
async def test_mixed_admission_errors_and_feature_invalidation(registry):
    cloud = registry["cloud"]
    result = await check(thinking="enabled", reasoning_effort="max", nodes={
        "intent": dict(model_id=cloud.registry_id),
        "rewrite": dict(thinking="disabled"),
        "generation": dict(temperature=0),
        "evaluation": dict(model_id=registry["dashscope"].registry_id, max_tokens=262145),
    })
    assert not result["valid"]
    errors = {e["field"]: e["code"] for e in result["errors"]}
    assert errors["nodes.intent.reasoning_effort"] == "MODEL_REASONING_EFFORT_UNSUPPORTED"
    assert errors["nodes.rewrite.reasoning_effort"] == "MODEL_REASONING_EFFORT_REQUIRES_THINKING"
    assert errors["nodes.correction.temperature"] == "MODEL_THINKING_TEMPERATURE_UNSUPPORTED"
    assert errors["nodes.evaluation.max_tokens"] == "MODEL_MAX_TOKENS_EXCEEDED"
    cloud.metadata["feature_verification"]["reasoning"]["digest"] = "stale"
    assert not cfg.generation_capabilities(cloud)["can_enable"]
    result = await check(chat_model_id=cloud.registry_id, thinking="disabled")
    assert {e["code"] for e in result["errors"]} == {"MODEL_FEATURE_NOT_VERIFIED_REASONING"}
    restricted = registered(reasoning_efforts=["low"])
    assert cfg.generation_capabilities(restricted)["reasoning_efforts"] == ["low"]
    assert cfg.workflow_efforts(replace(registry["deepseek"], model="unknown")) == []
    with pytest.raises(ValidationError):
        WorkflowConfig(reasoning_effort="medium")


@pytest.mark.asyncio
async def test_legacy_no_reasoning_and_unverified_stream(registry):
    # Verify JSON against this contract. An earlier reasoning-enabled digest is not valid here.
    model = registered(features=dict(reasoning="unsupported", streaming="unknown", json_object="verified"))
    registry["legacy"] = model
    result = await check(chat_model_id=model.registry_id, streaming=False)
    assert result["valid"], result["errors"]
    params = result["snapshot"]["bindings"]["generation"]["parameters"]
    assert params["thinking"] is None and params["temperature"] == 0.3
    assert not cfg.generation_capabilities(model)["can_disable"]
    result = await check(chat_model_id=model.registry_id)
    assert {e["field"] for e in result["errors"]} == {
        "nodes." + k + ".streaming" for k in ("generation", "correction", "direct", "system")}
    model.metadata["features"]["json_object"] = "unknown"
    result = await check(chat_model_id=model.registry_id, streaming=False)
    assert {e["code"] for e in result["errors"]} == {"MODEL_FEATURE_NOT_VERIFIED_JSON_OBJECT"}


def test_local_adapter_wire_and_no_unrequested_params():
    context = InvocationContext(graph_key="workflow")
    model = replace(registered(), adapter="llama_cpp", provider="local", metadata={})
    messages = [Message(role="user", content="test")]
    options = GenerationOptions(thinking="disabled")
    wire = gateway.build_payload(model, messages, options)
    assert wire["chat_template_kwargs"] == {"enable_thinking": False}
    gateway._check_workflow_payload(context, messages, options, model, wire)
    with pytest.raises(ModelError, match="WORKFLOW_PAYLOAD_MISMATCH"):
        gateway._check_workflow_payload(context, messages, GenerationOptions(), model, wire)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["deepseek", "dashscope", "cloud"])
@pytest.mark.parametrize("stream", [False, True])
async def test_wire_and_usage(registry, provider, stream, monkeypatch, caplog):
    model = registry[provider]
    effort = "inherit" if provider == "cloud" else "high"
    result = await check(chat_model_id=model.registry_id, thinking="enabled", reasoning_effort=effort)
    assert result["valid"], result["errors"]
    key = "generation" if stream else "intent"
    params = GenerationOptions.model_validate(result["snapshot"]["bindings"][key]["parameters"])
    sent = []
    usage = dict(prompt_tokens=8, completion_tokens=7, total_tokens=15,
                 completion_tokens_details=dict(reasoning_tokens=4), prompt_tokens_details=dict(cached_tokens=2))
    msg = dict(content="{}", reasoning_content="private-fixture")

    async def post(model, route, payload, timeout):
        assert timeout == 81 and model.max_retries == 0
        sent.append(payload)
        return dict(choices=[dict(message=msg, finish_reason="stop")], usage=usage)

    def respond(request):
        sent.append(json.loads(request.content))
        data = dict(choices=[dict(delta=msg, finish_reason="stop")], usage=usage)
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n")

    monkeypatch.setattr(gateway, "post_model", post)
    monkeypatch.setattr(gateway, "model_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(gateway, "record_stream_usage", lambda *a, **kw: None)
    record = AsyncMock()
    monkeypatch.setattr("app.services.model_attempt.record_call_async", record)
    messages = [Message(role="user", content="JSON")]
    context = InvocationContext(graph_key="workflow", node_execution_id=str(uuid4()))
    if stream:
        events = [e async for e in gateway.stream_chat(model, messages, params, context)]
        response = events[-1]["result"]
        record.assert_awaited_once()
        assert record.await_args.kwargs["ttft_ms"] is not None
        assert record.await_args.kwargs["reasoning_tokens"] == 4
        assert record.await_args.kwargs["agent_node_id"] == context.node_execution_id
    else:
        response = await gateway.invoke_chat(model, messages, params, context)
    assert len(sent) == 1 and sent[0]["stream"] is stream
    wire = sent[0]
    if provider == "deepseek":
        assert wire["thinking"] == {"type": "enabled"} and "enable_thinking" not in wire
        assert "temperature" not in wire
    else:
        assert wire["enable_thinking"] is True and "thinking" not in wire
    assert wire.get("reasoning_effort") == (None if provider == "cloud" else "high")
    assert response.content == "{}" and "private-fixture" not in caplog.text
    fields = token_fields(response.usage)
    assert fields["reasoning_tokens"] == 4 and fields["cached_input_tokens"] == 2
    assert fields["output_tokens"] == 7 and fields["total_tokens"] == 15
    assert token_fields(gateway._usage({"completion_tokens": 7}))["reasoning_tokens"] is None
    with pytest.raises(ModelError, match="WORKFLOW_PAYLOAD_MISMATCH"):
        gateway._check_workflow_payload(context, messages, params, model, dict(wire, reasoning_effort="low"))


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["development", "production"])
@pytest.mark.parametrize("mode", ["workflow", "agents"])
async def test_workbench_defaults_wire(registry, monkeypatch, target, mode):
    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", target)
    config = cfg.defaults()
    assert config.mode == "workflow" and config.strategy == "strict_rag" and not config.allow_fallback
    assert config.thinking == "disabled" and config.reasoning_effort == "inherit"
    assert config.retrieval.mode == "hybrid" and config.retrieval.top_k == 20
    assert config.rewrite_mode == "original_rewrite" and config.rerank.enabled and config.rerank.top_n == 5
    assert config.context.neighbors and config.context.before == config.context.after == 1
    assert config.context.budget == 8192 and config.evaluation == "hybrid"
    assert config.semantic_verification and config.max_corrections == 1
    result = await check(**config.model_copy(update={"mode": mode}).model_dump(exclude={"rerank"}))
    assert result["valid"], result["errors"]
    bindings = result["snapshot"]["bindings"]
    expected = ({"orchestrator", "research", "analysis"} if mode == "agents" else
                {"intent", "rewrite", "evaluation", "generation", "verification", "correction", "direct", "system"})
    assert set(bindings) == expected
    for key, binding in bindings.items():
        assert (binding["provider"], binding["model"]) == ("deepseek", "deepseek-flash")
        params = GenerationOptions.model_validate(binding["parameters"])
        assert params.streaming == (key not in cfg.STRUCTURED)
        payload = gateway.build_payload(registry["deepseek"], [Message(role="user", content="JSON")], params)
        assert payload["thinking"] == {"type": "disabled"} and "reasoning_effort" not in payload

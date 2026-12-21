"""No real inference, tools, credentials or persistence."""
import asyncio
import base64
from dataclasses import replace
import json
import struct
import zlib

import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.schemas.chat import GenerationOptions, Message, ResponseFormat, ToolDefinition
from app.schemas.providers import PROVIDERS
from app.services import chat_gateway as chat
from app.services.model_registry import Model, ModelError, _CAPABILITY_ADAPTERS


MODEL = Model("dashscope", "qwen4-max", "chat", "openai_vision",
              "https://offline-fixture.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", SecretStr("mock"))
USER = Message(role="user", content="Return JSON")
SCHEMA = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
TOOL = ToolDefinition(name="echo", parameters=SCHEMA)


@pytest.mark.parametrize("name", ["qwen4-max", "qwen4-35b-a3b"])
def test_thinking(name):
    model = replace(MODEL, model=name)
    default = chat.build_payload(model, [USER], GenerationOptions())
    assert set(default) == {"model", "stream", "messages"}
    for mode in ("enabled", "disabled"):
        wire = chat.build_payload(model, [USER], GenerationOptions(thinking=mode))
        assert wire == dict(default, enable_thinking=mode == "enabled")
    for effort in ("low", "high", "max"):
        options = GenerationOptions(reasoning_effort=effort, max_tokens=900)
        assert chat.build_payload(model, [USER], options) == dict(default, reasoning_effort=effort, max_tokens=900)
    restricted = replace(model, metadata={"reasoning_efforts": ["low"]})
    with pytest.raises(ModelError, match="EFFORT_UNSUPPORTED"):
        chat.build_payload(restricted, [USER], options)


@pytest.mark.parametrize("options", [
    {"thinking": "disabled", "reasoning_effort": "low"}, {"thinking_budget": 0},
    {"thinking_budget": 4096, "reasoning_effort": "low"}, {"thinking_budget": 1},
    {"chat_template_kwargs": {}}, {"reasoning_effort": "none"}, {"reasoning_effort": "xhigh"},
])
def test_public_contract_unchanged(options):
    with pytest.raises(ValidationError):
        GenerationOptions(**options)


@pytest.mark.parametrize("provider,adapter,key,value", [
    ("deepseek", "deepseek_chat", "thinking", {"type": "enabled"}),
    ("cloud", "openai_vision", "enable_thinking", True),
    ("local", "llama_cpp", "chat_template_kwargs", {"enable_thinking": True}),
    ("dashscope", "openai_vision", "enable_thinking", True),
])
def test_adapter_isolation(provider, adapter, key, value):
    assert _CAPABILITY_ADAPTERS[PROVIDERS[provider].adapter]["chat"] == adapter
    model = replace(MODEL, provider=provider, adapter=adapter,
                    model="qwen-other" if provider == "dashscope" else MODEL.model)
    assert chat.build_payload(model, [USER], GenerationOptions(thinking="enabled"))[key] == value
    options = GenerationOptions(reasoning_effort="high")
    if provider == "deepseek":
        assert chat.build_payload(model, [USER], options)["reasoning_effort"] == "high"
    else:
        with pytest.raises(ModelError, match="EFFORT_UNSUPPORTED"):
            chat.build_payload(model, [USER], options)


def test_35b_request_options():
    from app.schemas.chat import Qwen35BOptions

    model = replace(MODEL, model="qwen4-35b-a3b")
    wire = chat.build_payload(model, [USER], Qwen35BOptions(thinking_budget=4096, max_tokens=120))
    assert wire["thinking_budget"] == 4096 and wire["max_tokens"] == 120
    assert "reasoning_effort" not in wire and "chat_template_kwargs" not in wire
    assert Qwen35BOptions(reasoning_effort="none").thinking == "disabled"
    assert Qwen35BOptions(reasoning_effort="xhigh").reasoning_effort == "max"
    for conflict in ({"reasoning_effort": "low"}, {"thinking": "disabled"}):
        with pytest.raises(ValidationError):
            Qwen35BOptions(thinking_budget=4096, **conflict)


def image_url():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\x00\x00\xff\x00")) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def test_caption(monkeypatch):
    model = replace(MODEL, purpose="vlm_caption")
    parts = [{"type": "text", "text": "caption"}, {"type": "image_url", "image_url": {"url": image_url()}}]

    async def respond(model, path, payload, timeout):
        assert path == "chat/completions" and payload["messages"][0]["content"] == parts
        return {"id": "upstream", "choices": [{"finish_reason": "stop",
                "message": {"reasoning_content": "private", "content": "green"}}]}

    monkeypatch.setattr(chat, "post_model", respond)
    result = asyncio.run(chat.invoke_chat(model, [Message(role="user", content=parts)]))
    assert result.content == "green" and result.reasoning.content == "private"
    assert result.provider_response_id == "upstream" and result.usage == {}


@pytest.mark.parametrize("kind,body,finish,error", [
    ("json_object", "{}", "stop", None), ("json_schema", '{"n":1}', "stop", None),
    ("json_object", "[1]", "stop", "JSON_OUTPUT_INVALID"),
    ("json_schema", "{", "stop", "JSON_OUTPUT_INVALID"),
    ("json_schema", '{"n":"1"}', "stop", "SCHEMA_MISMATCH"),
    ("json_schema", "", "stop", "OUTPUT_EMPTY"),
    ("json_schema", '{"n":1}', "length", "OUTPUT_TRUNCATED"),
])
def test_structured(kind, body, finish, error):
    fmt = ResponseFormat(type=kind, schema=SCHEMA if kind == "json_schema" else None)
    options = GenerationOptions(response_format=fmt)
    assert chat.build_payload(MODEL, [USER], options)["response_format"] == {"type": "json_object"}

    def parse():
        return chat._result(MODEL, {"content": body, "reasoning_content": "private"}, finish, None,
                            "mock", chat._start(MODEL, chat.InvocationContext()), options, ())

    if error:
        with pytest.raises(ModelError, match=error):
            parse()
    else:
        assert parse().content == body


def stream(monkeypatch, deltas, finish, done=True, tools=()):
    chunks = [{"id": "upstream", "choices": [{"delta": {"reasoning_content": "private"}}]}, {"choices": []}]
    chunks.extend({"choices": [{"delta": delta}]} for delta in deltas)
    chunks.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    chunks.append({"choices": [], "usage": {"total_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 3},
                                           "prompt_tokens_details": {"cached_tokens": 2}}})
    data = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
    if done:
        data += "data: [DONE]\n\n"

    def respond(request):
        payload = json.loads(request.content)
        assert payload["stream_options"]["include_usage"] and payload["stream"]
        if tools:
            assert payload["tools"][0]["function"]["parameters"] == SCHEMA
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=data)

    monkeypatch.setattr(chat, "model_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(chat, "record_stream_usage", lambda *a, **kw: None)

    async def collect():
        return [e async for e in chat.stream_chat(MODEL, [USER], tools=tools)]

    return asyncio.run(collect())


def test_stream(monkeypatch):
    events = stream(monkeypatch, [{"content": "ok"}], "stop")
    assert [e["type"] for e in events] == ["reasoning_content", "content", "usage", "completed"]
    result = events[-1]["result"]
    assert result.finish_reason == "stop" and result.provider_response_id == "upstream"
    assert result.content == "ok" and result.reasoning.content == "private"
    assert result.usage == {"total_tokens": 12, "reasoning_tokens": 3, "prompt_cache_hit_tokens": 2}


@pytest.mark.parametrize("finish,done,error", [
    ("stop", False, "STREAM_INCOMPLETE"), ("stop", True, "OUTPUT_EMPTY"), ("length", True, "OUTPUT_TRUNCATED"),
])
def test_incomplete(monkeypatch, finish, done, error):
    with pytest.raises(ModelError, match=error):
        stream(monkeypatch, [] if done else [{"content": "partial"}], finish, done)


def test_tools(monkeypatch):
    deltas = [{"tool_calls": [{"index": 0, "id": "call1", "type": "function",
                               "function": {"name": "echo", "arguments": '{"n":'}}]},
              {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}]
    result = stream(monkeypatch, deltas, "tool_calls", tools=[TOOL])[-1]["result"]
    assert result.content is None and result.finish_reason == "tool_calls"
    call, = result.tool_calls
    assert call.id == "call1" and json.loads(call.function.arguments) == {"n": 1}
    messages = [USER, Message(role="assistant", tool_calls=(call,), reasoning=result.reasoning),
                Message(role="tool", tool_call_id=call.id, content='{"n":1}')]
    wire = chat.build_payload(MODEL, messages, GenerationOptions(), [TOOL])
    assert wire["messages"][-1]["tool_call_id"] == "call1"
    assert "private" not in json.dumps(wire)

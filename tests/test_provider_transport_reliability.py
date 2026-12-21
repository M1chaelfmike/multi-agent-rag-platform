"""Offline HTTPX/HTTPCore tests. Only the socket backend and resolver are replaced."""
import asyncio
from dataclasses import replace
import errno
from ipaddress import ip_address
import json
import ssl
from unittest.mock import AsyncMock
from uuid import uuid4

import anyio
import httpcore
import httpx
import pytest
from pydantic import SecretStr

from app.schemas.chat import Message
from app.services import chat_gateway, model_calls, model_registry as registry, provider_transport as net

pytestmark = pytest.mark.asyncio
HOST = "api.deepseek.com"
URL = "https://" + HOST
TARGET = ("https", HOST, 443)
IPS = ["8.8.8.8", "1.1.1.1", "9.9.9.9"]
MODEL = registry.Model("deepseek", "fixture", "chat", "deepseek_chat", URL, SecretStr("AUTH_PRIVATE"))
BODY = {"prompt": "BODY_PRIVATE"}
_real_connect_tcp = httpcore.AnyIOBackend.connect_tcp


class Socket(httpcore.AsyncNetworkStream):
    def __init__(self, wire, action):
        self.wire, self.action = wire, action
        self.returned = False

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        assert ssl_context.check_hostname and ssl_context.verify_mode == ssl.CERT_REQUIRED
        assert server_hostname == HOST
        if self.action == "tls":
            try:
                try:
                    raise ssl.SSLEOFError(8, "PRIVATE_TLS")
                except ssl.SSLEOFError:
                    raise anyio.EndOfStream from None
            except anyio.EndOfStream as exc:
                raise httpcore.ConnectError("PRIVATE_TLS") from exc
        if self.action == "cert":
            raise httpcore.ConnectError("PRIVATE_CERT") from ssl.SSLCertVerificationError(1, "PRIVATE_CERT")
        if self.action == "unknown":
            raise httpcore.ConnectError("PRIVATE_UNKNOWN")
        return self

    async def write(self, buffer, timeout=None):
        self.wire.writes.append(buffer)
        if self.action in ("write", "write_reply"):
            raise httpcore.WriteError("PRIVATE_WRITE") from ConnectionResetError(errno.ECONNRESET, "reset")

    async def read(self, max_bytes, timeout=None):
        if self.action == "late_connect_error":
            raise httpcore.ConnectError("after send") from ConnectionResetError(errno.ECONNRESET, "reset")
        if self.action == "timeout":
            raise httpcore.ReadTimeout("PRIVATE_READ")
        if self.action in ("reset", "write"):
            raise httpcore.ReadError("PRIVATE_READ")
        if self.returned:
            if self.action == "interrupt":
                raise httpcore.ReadError("PRIVATE_STREAM")
            return b""
        self.returned = True
        body = self.wire.response
        size = len(body) + (100 if self.action == "interrupt" else 0)
        return (b"HTTP/1.1 200 OK\r\nContent-Type: " + self.wire.content_type +
                b"\r\nContent-Length: " + str(size).encode() + b"\r\n\r\n" + body)

    async def aclose(self):
        pass

    def get_extra_info(self, info):
        return None


@pytest.fixture
def wire(monkeypatch):
    class Wire:
        addresses = IPS
        actions = ["ok"]
        connects = []
        writes = []
        resolves = 0
        content_type = b"application/json"
        response = b'{"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}'

    w = Wire()

    def resolve(host, port, networks):
        assert (host, port, networks) == (HOST, 443, None)
        w.resolves += 1
        return [ip_address(x) for x in w.addresses]

    async def connect(self, host, port, timeout, **kwargs):
        assert host in IPS and port == 443
        w.connects.append((host, timeout))
        action = w.actions[len(w.connects) - 1]
        if action == "refused":
            raise httpcore.ConnectError("PRIVATE_TCP") from ConnectionRefusedError(errno.ECONNREFUSED, "refused")
        if action == "deny":
            raise httpcore.ConnectError("denied") from PermissionError(errno.EACCES, "denied")
        if action == "cancel":
            raise asyncio.CancelledError
        if action == "wait":
            await asyncio.sleep(10)
        if action == "expired":
            await asyncio.sleep(0.04)
            raise httpcore.ConnectError("slow") from ConnectionRefusedError(errno.ECONNREFUSED, "refused")
        return Socket(w, action)

    monkeypatch.setattr(net, "_resolve", resolve)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)
    token = net.provider_endpoints.set({TARGET: None})
    try:
        yield w
    finally:
        net.provider_endpoints.reset(token)


async def post(**kwargs):
    async with httpx.AsyncClient(transport=net.model_transport(), trust_env=False) as client:
        return await client.post(URL + "/chat/completions", json=BODY,
                                 headers={"Authorization": "Bearer AUTH_PRIVATE"}, **kwargs)


@pytest.mark.parametrize("addresses", [IPS[:1], IPS])
async def test_first_success(wire, addresses):
    wire.addresses = addresses
    assert (await post()).status_code == 200
    assert wire.resolves == 1 and len(wire.connects) == 1


async def test_real_tls_eof_before_http(wire, monkeypatch, caplog):
    """Drop a real ClientHello on loopback. The second connection is an offline stream."""
    received = []

    async def close_during_handshake(reader, writer):
        received.append(await reader.read(8192))
        writer.close()
        await writer.wait_closed()

    async with await asyncio.start_server(close_during_handshake, "127.0.0.1", 0) as server:
        loopback_port = server.sockets[0].getsockname()[1]
        hosts = []

        async def connect(self, host, port, **kwargs):
            assert port == 443
            hosts.append(host)
            if host == IPS[0]:
                return await _real_connect_tcp(self, "127.0.0.1", loopback_port, timeout=2)
            return Socket(wire, "ok")

        monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)
        with caplog.at_level("INFO", logger="uvicorn.error"):
            response = await post(timeout=4)
    assert hosts == IPS[:2] and wire.resolves == 1
    assert response.status_code == 200 and b"".join(wire.writes).count(b"BODY_PRIVATE") == 1
    assert len(received) == 1 and received[0].startswith(b"\x16\x03")
    assert b"POST " not in received[0] and b"PRIVATE" not in received[0]
    assert "SSLEOFError" in caplog.text and "switch=True" in caplog.text


@pytest.mark.parametrize("first", ["refused", "tls"])
async def test_switch_once_with_real_core_trace(wire, first, caplog):
    wire.actions = [first, "ok"]
    wire.addresses = [IPS[0], IPS[0], "::ffff:" + IPS[0], *IPS[1:]]
    logical = uuid4()
    events = []

    async def trace(name, info):
        events.append(name)

    with caplog.at_level("INFO", logger="uvicorn.error"), model_calls.call_context(logical_id=logical):
        response = await post(extensions={"trace": trace})
    assert response.status_code == 200
    assert wire.resolves == 1 and [host for host, _ in wire.connects] == IPS[:2]
    assert events.count("connection.connect_tcp.started") == 2
    raw = b"".join(wire.writes)
    assert raw.count(b"POST /chat/completions ") == raw.count(b"BODY_PRIVATE") == 1
    assert b"Host: api.deepseek.com" in raw and raw.count(b"AUTH_PRIVATE") == 1
    assert "PRIVATE" not in caplog.text and "authorization" not in caplog.text.lower()
    assert str(logical) in caplog.text and "provider=deepseek" in caplog.text
    assert "switch=True" in caplog.text and "attempt=2" in caplog.text and "result=http_200" in caplog.text
    if first == "tls":
        assert "SSLEOFError" in caplog.text and "errno=8" in caplog.text and "phase=tls" in caplog.text


@pytest.mark.parametrize("addresses", [[], ["127.0.0.1"], [*IPS, "169.254.169.254"],
                                        [IPS[0], "198.18.0.2"], [IPS[0], "::ffff:10.0.0.1"]])
async def test_all_addresses_checked_before_dispatch(wire, addresses):
    wire.addresses = addresses
    with pytest.raises(net.ConfigurationError):
        await post()
    assert not wire.connects and not wire.writes


async def test_no_authorization_no_dns(wire):
    transport = net.ProviderAsyncTransport({})
    with pytest.raises(net.ConfigurationError):
        await transport.handle_async_request(httpx.Request("GET", URL))
    assert not wire.resolves


@pytest.mark.parametrize("action,error", [
    ("cert", httpx.ConnectError), ("unknown", httpx.ConnectError), ("deny", httpx.ConnectError),
    ("write", httpx.ReadError), ("reset", httpx.ReadError), ("timeout", httpx.ReadTimeout),
    ("late_connect_error", httpx.ConnectError),
    ("cancel", asyncio.CancelledError),
])
async def test_never_replay(wire, action, error):
    wire.actions = [action]
    with pytest.raises(error):
        await post()
    assert len(wire.connects) == 1


async def test_one_distinct_address_only(wire):
    wire.addresses = [IPS[0]] * 3
    wire.actions = ["refused"]
    with pytest.raises(httpx.ConnectError):
        await post()
    assert len(wire.connects) == 1


async def test_write_failure_with_early_reply_never_switches(wire):
    # HTTP/1.1 permits a response even if the peer stops reading the request.
    wire.actions = ["write_reply"]
    assert (await post()).status_code == 200
    assert len(wire.connects) == 1 and len(wire.writes) == 1


async def test_elapsed_connect_budget_blocks_switch(wire):
    wire.actions = ["expired"]
    with pytest.raises(httpx.ConnectError):
        await post(timeout=0.025)
    assert len(wire.connects) == 1


async def test_second_attempt_bound_without_outer_timeout(wire):
    wire.actions = ["tls", "wait"]
    with pytest.raises(httpx.ConnectTimeout):
        await post(timeout=1)
    assert len(wire.connects) == 2 and not wire.writes


async def test_no_trace_no_switch_and_handoff_checked_twice(wire):
    guard = AsyncMock(side_effect=httpx.ConnectError("no trace"))
    async with httpx.AsyncClient(transport=net.ProviderAsyncTransport({TARGET: None}, handoff=guard)) as client:
        with pytest.raises(httpx.ConnectError):
            await client.post(URL)
    guard.assert_awaited_once()
    assert not wire.connects

    checked = []

    async def handoff(send, request):
        checked.append(request.url.host)
        if len(checked) > 1:
            raise PermissionError
        return await send(request)

    wire.actions = ["tls"]
    async with httpx.AsyncClient(transport=net.ProviderAsyncTransport({TARGET: None}, handoff=handoff)) as client:
        with pytest.raises(PermissionError):
            await client.post(URL)
    assert checked == IPS[:2] and len(wire.connects) == 1


async def test_failure_after_two_retains_public_error(wire, monkeypatch):
    wire.actions = ["tls", "refused"]
    record = AsyncMock()
    monkeypatch.setattr("app.services.model_attempt.record_call_async", record)
    with pytest.raises(registry.ModelError, match="PROVIDER_UNREACHABLE"):
        await registry.post_model(MODEL, "chat/completions", BODY, 5)
    assert len(wire.connects) == 2 and not wire.writes
    record.assert_awaited_once()
    assert not record.await_args.kwargs["success"]


async def test_remaining_budget_and_outer_deadline(wire, monkeypatch):
    wire.actions = ["tls", "wait"]
    monkeypatch.setattr("app.services.model_attempt.record_call_async", AsyncMock())
    with pytest.raises(registry.ModelError, match="PROVIDER_TIMEOUT"):
        await registry.post_model(MODEL, "chat/completions", BODY, 1)
    assert len(wire.connects) == 2 and 0 < wire.connects[1][1] < wire.connects[0][1]
    assert not wire.writes


async def test_stream_read_failure_is_final(wire, caplog):
    caplog.set_level("INFO", logger="uvicorn.error")
    wire.actions = ["interrupt"]
    async with httpx.AsyncClient(transport=net.model_transport()) as client:
        async with client.stream("POST", URL, json=BODY) as response:
            with pytest.raises(httpx.ReadError):
                await response.aread()
    assert len(wire.connects) == 1
    assert "result=body_failed" in caplog.text and "PRIVATE_STREAM" not in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
async def test_one_metered_call_on_fallback(wire, monkeypatch, streaming):
    wire.actions = ["tls", "ok"]
    sink = AsyncMock()
    monkeypatch.setattr(model_calls, "_write", sink)
    logical = uuid4()
    with model_calls.call_context(logical_id=logical, manager="test"):
        if streaming:
            wire.content_type = b"text/event-stream"
            events = [{"choices": [{"delta": {"content": "ok"}}]},
                      {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                      {"choices": [], **json.loads(wire.response)}]
            wire.response = ("".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n").encode()
            model = replace(MODEL, adapter="openai_vision")
            data = [e async for e in chat_gateway.stream_chat(model, [Message(role="user", content="BODY_PRIVATE")])]
            assert data[-1]["type"] == "completed"
        else:
            await registry.post_model(MODEL, "chat/completions", BODY, 5)
    assert len(wire.connects) == 2 and b"".join(wire.writes).count(b"BODY_PRIVATE") == 1
    sink.assert_awaited_once()
    row = sink.await_args.args[1]
    assert row["logical_id"] == str(logical) and row["retry_count"] == 0
    assert row["success"] and row["total_tokens"] == 7

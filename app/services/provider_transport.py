"""Outbound transport for managed providers, including connection diagnostics."""

import asyncio
from contextvars import ContextVar
import errno
from ipaddress import IPv4Address, ip_address, ip_network
import logging
import os
import socket
import ssl
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.providers import PROVIDERS, valid_dashscope_endpoint


provider_endpoints = ContextVar("provider_endpoints", default=None)
FAKE_IP = ip_network("198.18.0.0/15")
LOCAL_METADATA = ip_address("100.100.100.200")
_log = logging.getLogger("uvicorn.error")


def origin(endpoint):
    url = urlsplit(str(endpoint))
    return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)


def authorize(provider, endpoint):
    from app.services.connection_diagnostics import _is_host_allowlisted

    scheme, host, port = origin(endpoint)
    if not host or (provider != "local" and scheme != "https"):
        raise ConfigurationError("PROVIDER_ENDPOINT_INVALID", 422)
    official = PROVIDERS[provider].endpoint
    if provider == "dashscope":
        # Deployment overrides must never authorize other hosts or plan endpoints.
        if not valid_dashscope_endpoint(endpoint):
            raise ConfigurationError("PROVIDER_TARGET_DENIED", 422)
    elif (not official or origin(official) != (scheme, host, port)) and not _is_host_allowlisted(host, port):
        raise ConfigurationError("PROVIDER_TARGET_DENIED", 422)
    if host in {"localhost", "host.docker.internal", "gateway.docker.internal", "metadata.google.internal", "instance-data"}:
        raise ConfigurationError("PROVIDER_TARGET_DENIED", 422)
    return scheme, host, port


_EMBEDDING_REGIONS = {
    "qwen3.7-text-embedding": {"cn-beijing", "ap-southeast-1"},
    "qwen3.7-text-embedding-flash": {"cn-beijing"},
    "text-embedding-v4": {"cn-beijing", "ap-southeast-1", "cn-hongkong"},
}


def dashscope_url(endpoint, route, model):
    """Accept a validated compatible-mode base only. Never take a URL from model metadata."""
    _, host, _ = authorize("dashscope", endpoint)
    if route == "embeddings" and model in _EMBEDDING_REGIONS:
        region = {
            "dashscope.aliyuncs.com": "cn-beijing",
            "dashscope-intl.aliyuncs.com": "ap-southeast-1",
            "cn-hongkong.dashscope.aliyuncs.com": "cn-hongkong",
        }.get(host, host.split(".")[1])
        if region not in _EMBEDDING_REGIONS[model]:
            raise ConfigurationError("PROVIDER_MODEL_ROUTE_MISSING", 422)
    if route in ("chat/completions", "embeddings"):
        return f"https://{host}/compatible-mode/v1/{route}"
    if (route == "rerank" and host.endswith(".cn-beijing.maas.aliyuncs.com")
            and not host.startswith("trial.")):
        return f"https://{host}/compatible-api/v1/reranks"
    raise ConfigurationError("PROVIDER_MODEL_ROUTE_MISSING", 422)


def use_alidns(host, port, networks):
    # Called after authorization. Local and custom destinations stay on Docker DNS.
    return (networks is None and port == 443 and os.getenv("CDP_PROVIDER_ALIDNS") == "1"
            and (host in {origin(PROVIDERS[key].endpoint)[1] for key in ("cloud", "deepseek")}
                 or valid_dashscope_endpoint(f"https://{host}/compatible-mode/v1")))


def _answer_addresses(payload, host):
    if (payload["Status"] != 0 or payload["TC"] is not False
            or payload["Question"] != {"name": host + ".", "type": 1}):
        raise ValueError
    name = host + "."
    answers = payload["Answer"]
    for _ in range(16):
        records = [row for row in answers if row["name"].lower() == name]
        aliases = [row["data"].lower() for row in records if row["type"] == 5]
        addresses = [IPv4Address(row["data"]) for row in records if row["type"] == 1]
        if not aliases and addresses:
            return addresses
        if len(aliases) != 1 or addresses:
            break
        name = aliases[0]
    raise ValueError


def _alidns_addresses(host):
    # Bootstrap the resolver without querying the TUN. Verify its DNS name over TLS.
    with httpx.Client(verify=ssl.create_default_context(), trust_env=False, timeout=3) as client:
        for resolver in ("223.5.5.5", "223.6.6.6"):
            try:
                response = client.get(
                    f"https://{resolver}/resolve", params={"name": host, "type": "A"},
                    headers={"Host": "dns.alidns.com"}, extensions={"sni_hostname": "dns.alidns.com"},
                )
                response.raise_for_status()
                return _answer_addresses(response.json(), host)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
                continue
    raise ConfigurationError("PROVIDER_DNS_FAILED", 422)


def _resolve(host, port, networks):
    if use_alidns(host, port, networks):
        return _alidns_addresses(host)
    try:
        records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ConfigurationError("PROVIDER_DNS_FAILED", 422) from None
    return [ip_address(record[4][0]) for record in records if record[0] in {socket.AF_INET, socket.AF_INET6}]


def vetted_addresses(host, port, networks):
    addresses = []
    for address in _resolve(host, port, networks):
        if address.version == 6 and address.ipv4_mapped:
            address = address.ipv4_mapped
        if (address in FAKE_IP or address == LOCAL_METADATA or address.is_link_local
                or address.is_loopback or address.is_multicast or address.is_unspecified
                or (networks is None and not address.is_global)
                or (networks is not None and not any(address in network for network in networks))):
            raise ConfigurationError("PROVIDER_DNS_NOT_AUTHORIZED", 422)
        addresses.append(str(address))
    if not addresses:
        raise ConfigurationError("PROVIDER_DNS_FAILED", 422)
    # Validate the whole answer before selecting even the first address.
    return tuple(dict.fromkeys(addresses))


def vetted_address(host, port, networks):
    return vetted_addresses(host, port, networks)[0]


def destination_policy(provider, endpoint):
    target = authorize(provider, endpoint)
    if provider != "local":
        return target, None
    try:
        networks = tuple(ip_network(value.strip()) for value in os.environ.get("CDP_PROVIDER_LOCAL_NETWORKS", "").split(",")
                         if value.strip())
    except ValueError:
        raise ConfigurationError("PROVIDER_NETWORK_POLICY_INVALID") from None
    return target, networks


def _route(request, policies):
    from app.services.model_egress import restricted, DENIED
    target = origin(request.url)
    if restricted() and not policies.get(target):
        raise ConfigurationError(DENIED, 403)
    if target not in policies:
        raise ConfigurationError("PROVIDER_TARGET_DENIED", 422)
    return target


def _pin(request, target, address):
    _, host, _ = target
    request.headers["Host"] = request.url.netloc.decode("ascii")
    request.extensions["sni_hostname"] = host
    request.url = request.url.copy_with(host=address)


def _provider(target):
    for key, template in PROVIDERS.items():
        if template.endpoint and origin(template.endpoint) == target:
            return key
    if valid_dashscope_endpoint(f"https://{target[1]}/compatible-mode/v1"):
        return "dashscope"
    return "managed"


def _chain(exc):
    errors = []
    while exc is not None and len(errors) < 12 and all(exc is not e for e in errors):
        errors.append(exc)
        # AnyIO translates TLS EOF into EndOfStream "from None". Keep that SSL
        # type for classification even though its text must never be logged.
        hidden_ssl = isinstance(exc.__context__, ssl.SSLError)
        exc = exc.__cause__ or (exc.__context__ if hidden_ssl or not exc.__suppress_context__ else None)
    return errors


class _ConnectionAttempt:
    """Only a traced, failed connect on this exact request can authorize a second IP."""

    def __init__(self, provider, call_id, count, address, number, dns_ms, previous_trace=None):
        self.provider, self.call_id = provider, call_id
        self.count, self.address, self.number = count, address, number
        self.dns_ms = dns_ms
        self.started = monotonic()
        self.times = {}
        self.phase = "connect"
        self.connect_budget = None
        self.previous_trace = previous_trace
        self.failure = []
        self.sealed = False

    def errors(self, exc):
        errors = _chain(exc)
        for i, error in enumerate(errors):
            if self.failure and error is self.failure[0]:
                return errors[:i] + self.failure
        return errors

    def record(self, result, exc=None, *, switch=False):
        # Never serialize an exception message, a request, a URL or response data.
        errors = self.errors(exc)
        _log.info(
            "provider_transport provider=%s call=%s candidates=%d target=%s attempt=%d "
            "phase=%s dns_ms=%d tcp_ms=%s tls_ms=%s elapsed_ms=%d switch=%s result=%s errors=%s errno=%s",
            self.provider, self.call_id, self.count, self.address, self.number,
            self.phase, self.dns_ms, self.times.get("tcp"), self.times.get("tls"),
            round((monotonic() - self.started) * 1000), switch, result,
            ">".join(f"{type(e).__module__}.{type(e).__name__}" for e in errors) or "-",
            next((e.errno for e in reversed(errors) if isinstance(e, OSError) and type(e.errno) is int), None),
        )

    async def trace(self, event, info):
        if self.previous_trace is not None:
            await self.previous_trace(event, info)
        stage, _, action = event.rpartition(".")
        phase = {"connection.connect_tcp": "tcp", "connection.start_tls": "tls"}.get(stage)
        if not phase:
            # Includes pooled connections, HTTP/1.1 and HTTP/2 writes and unknown events.
            self.sealed = True
            self.phase = "http"
            if self.connect_budget is not None and not self.connect_budget.expired():
                self.connect_budget.reschedule(None)
                self.connect_budget = None
            if stage.endswith(".receive_response_body") and action == "failed":
                exc = info.get("exception")
                if isinstance(exc, Exception):
                    self.record("body_failed", exc)
        elif action == "started" and not self.failure and phase not in self.times:
            if phase == "tls" and "tcp" not in self.times:
                self.sealed = True
            self.phase = phase
            self.phase_start = monotonic()
        elif self.phase == phase and action in ("complete", "failed"):
            self.times[phase] = round((monotonic() - self.phase_start) * 1000)
            if action == "failed":
                # The connection pool may re-raise from None, removing the original cause.
                self.failure = _chain(info.get("exception"))
        else:
            self.sealed = True

    def can_switch(self, exc):
        if self.sealed or not self.failure or not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
            return False
        errors = self.errors(exc)
        if not any(self.failure[0] is e for e in errors):
            return False
        if any(isinstance(e, (asyncio.CancelledError, PermissionError, ConfigurationError))
               or (isinstance(e, ssl.SSLError) and not isinstance(e, ssl.SSLEOFError)) for e in errors):
            return False
        return isinstance(exc, httpx.ConnectTimeout) or any(
            isinstance(e, ssl.SSLEOFError) or (isinstance(e, OSError) and e.errno in {
                errno.ECONNREFUSED, errno.ECONNRESET, errno.ECONNABORTED, errno.EHOSTUNREACH,
                errno.ENETUNREACH, errno.ETIMEDOUT, errno.EPIPE,
            }) for e in errors)


class ProviderAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, policies, *, handoff=None):
        self.handoff = handoff
        self.policies = policies
        self.transports = {}

    async def handle_async_request(self, request):
        from app.services.model_calls import call_context

        target = _route(request, self.policies)
        with call_context() as logical_id:
            try:
                call_id = UUID(str(logical_id))
            except ValueError:
                call_id = uuid4()
        provider = "local" if self.policies[target] is not None else _provider(target)
        started = monotonic()
        connect = request.extensions.get("timeout", {}).get("connect")
        deadline = None if connect is None else started + connect
        if target not in self.transports:
            self.transports[target] = httpx.AsyncHTTPTransport(verify=ssl.create_default_context(), trust_env=False)
        dns_start = monotonic()
        try:
            addresses = await asyncio.to_thread(vetted_addresses, *target[1:], self.policies[target])
        except (Exception, asyncio.CancelledError) as exc:
            diagnostic = _ConnectionAttempt(provider, call_id, 0, "-", 0, round((monotonic() - dns_start) * 1000))
            diagnostic.phase = "dns"
            diagnostic.record("failed", exc)
            raise
        dns_ms = round((monotonic() - dns_start) * 1000)
        send = self.transports[target].handle_async_request
        previous = request.extensions.get("trace")
        for number, address in enumerate(addresses[:2], 1):
            attempt = _ConnectionAttempt(provider, call_id, len(addresses), address, number, dns_ms, previous)
            pinned = httpx.Request(request.method, request.url, headers=request.headers,
                                   stream=request.stream, extensions=request.extensions)
            _pin(pinned, target, address)
            pinned.extensions["trace"] = attempt.trace
            try:
                response = await self._dispatch(send, pinned, attempt, deadline)
            except (Exception, asyncio.CancelledError) as exc:
                switch = (number == 1 and len(addresses) > 1 and not asyncio.current_task().cancelling()
                          and (deadline is None or monotonic() < deadline) and attempt.can_switch(exc))
                attempt.record("failed", exc, switch=switch)
                if not switch:
                    raise
            else:
                attempt.record(f"http_{response.status_code}")
                return response

    async def _dispatch(self, send, request, attempt, deadline):
        if attempt.number == 1 or deadline is None:
            return await self._send(send, request)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise httpx.ConnectTimeout("Provider connection deadline exceeded")
        request.extensions["timeout"] = dict(request.extensions["timeout"], connect=remaining)
        # HTTPX gives TCP and TLS separate timeouts. Share the remaining time
        # until HTTP starts; the original outer model deadline stays in force.
        budget = asyncio.timeout(remaining)
        try:
            async with budget:
                attempt.connect_budget = budget
                return await self._send(send, request)
        except TimeoutError as exc:
            if not budget.expired():
                raise
            raise httpx.ConnectTimeout("Provider connection deadline exceeded") from exc

    async def _send(self, send, request):
        if self.handoff:
            return await self.handoff(send, request)
        return await send(request)

    async def aclose(self):
        for transport in self.transports.values():
            await transport.aclose()
        self.transports.clear()


class ProviderSyncTransport(httpx.BaseTransport):
    def __init__(self, policies):
        self.policies = policies
        self.transport = httpx.HTTPTransport(verify=ssl.create_default_context(), trust_env=False)
        if len(policies) != 1:
            raise ValueError("One destination is required for a synchronous model client")

    def handle_request(self, request):
        target = _route(request, self.policies)
        _pin(request, target, vetted_address(*target[1:], self.policies[target]))
        return self.transport.handle_request(request)

    def close(self):
        self.transport.close()


def model_transport(endpoint=None, *, synchronous=False):
    policies = provider_endpoints.get()
    if policies is None:
        from app.db.bootstrap_runtime import bootstrap_store

        if bootstrap_store().managed:
            raise ConfigurationError("PROVIDER_CONFIGURATION_REQUIRED")
        return None
    if endpoint is not None:
        target = origin(endpoint)
        if target not in policies:
            raise ConfigurationError("PROVIDER_TARGET_DENIED", 422)
        policies = {target: policies[target]}
    return ProviderSyncTransport(policies) if synchronous else ProviderAsyncTransport(policies)

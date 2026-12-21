"""Service-specific outbound connections to vetted, pinned deployment targets."""

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from ipaddress import ip_address, ip_network
import os
import socket
import ssl
from urllib.parse import urlsplit

import httpx
import urllib3
from minio import Minio

from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.infrastructure import MinioSettings


@dataclass(frozen=True)
class Target:
    scheme: str
    host: str
    port: int
    address: str

    @property
    def authority(self):
        name = f"[{self.host}]" if ":" in self.host else self.host
        return f"{name}:{self.port}"

    @property
    def numeric_authority(self):
        name = f"[{self.address}]" if ":" in self.address else self.address
        return f"{name}:{self.port}"


async def authorize(service: str, endpoint) -> Target:
    url = urlsplit(str(endpoint))
    host, port = url.hostname, url.port or (443 if url.scheme == "https" else 80)
    authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    allowed = {item.strip().lower() for item in os.getenv("CDP_INFRASTRUCTURE_TARGETS", "").split(",")}
    if f"{service}={authority}" not in allowed or host in {"localhost", "host.docker.internal", "gateway.docker.internal", "metadata.google.internal"}:
        raise ConfigurationError("INFRASTRUCTURE_TARGET_DENIED", 422)
    try:
        networks = tuple(ip_network(item.strip()) for item in os.getenv("CDP_INFRASTRUCTURE_NETWORKS", "").split(",") if item.strip())
        async with asyncio.timeout(3):
            dns = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError, TimeoutError):
        raise ConfigurationError("INFRASTRUCTURE_TARGET_UNREACHABLE", 503) from None
    ips = []
    for *_, address in dns:
        ip = ip_address(address[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if (ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved
                or ip in ip_network("198.18.0.0/15") or ip == ip_address("100.100.100.200") or not any(ip in subnet for subnet in networks)):
            raise ConfigurationError("INFRASTRUCTURE_ADDRESS_DENIED", 422)
        ips.append(ip)
    if not ips:
        raise ConfigurationError("INFRASTRUCTURE_TARGET_UNREACHABLE")
    return Target(url.scheme, host, port, str(ips[0]))


def owned_resources(settings):
    if isinstance(settings, MinioSettings):
        allowed = {name.strip() for name in os.getenv("CDP_INFRASTRUCTURE_BUCKETS", "").split(",")}
        if not all(settings.buckets) or not set(settings.buckets) <= allowed or "a-bucket" in settings.buckets:
            raise ConfigurationError("INFRASTRUCTURE_BUCKET_NOT_OWNED", 422)
    elif hasattr(settings, "database"):
        allowed = {name.strip() for name in os.getenv("CDP_INFRASTRUCTURE_MILVUS_DATABASES", "").split(",")}
        if not settings.database or settings.database not in allowed or settings.database.lower() == "default":
            raise ConfigurationError("INFRASTRUCTURE_DATABASE_NOT_OWNED", 422)


def minio_client(target, buckets, credentials, timeout):
    # Preserve the HTTP origin for SigV4, SNI and hostname verification while
    # the actual TCP connection uses the vetted address.
    class PinnedHTTP(urllib3.connection.HTTPConnection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._dns_host = target.address

    class PinnedHTTPS(urllib3.connection.HTTPSConnection):
        def __init__(self, *args, **kwargs):
            kwargs.update(server_hostname=target.host, assert_hostname=target.host)
            super().__init__(*args, **kwargs)
            self._dns_host = target.address

    class HTTPPool(urllib3.HTTPConnectionPool):
        ConnectionCls = PinnedHTTP

    class HTTPSPool(urllib3.HTTPSConnectionPool):
        ConnectionCls = PinnedHTTPS

    class Pool(urllib3.PoolManager):
        def urlopen(self, method, url, redirect=False, **kwargs):
            parsed = urlsplit(url)
            bucket = parsed.path.partition("/")[2].partition("/")[0]
            if (parsed.hostname != target.host or (parsed.port or (443 if parsed.scheme == "https" else 80)) != target.port
                    or parsed.scheme != target.scheme or bucket not in buckets):
                raise ConfigurationError("INFRASTRUCTURE_MINIO_REQUEST_DENIED", 422)
            return super().urlopen(method, url, redirect=False, **kwargs)

    pool = Pool(retries=False, timeout=urllib3.Timeout(connect=min(timeout, 5), read=timeout), cert_reqs="CERT_REQUIRED")
    pool.pool_classes_by_scheme = {"http": HTTPPool, "https": HTTPSPool}
    client = Minio(target.authority, secure=target.scheme == "https", region="us-east-1",
                   access_key=credentials["access_key"].get_secret_value(),
                   secret_key=credentials["secret_key"].get_secret_value(), http_client=pool)
    return client, pool


def milvus_client(target, settings, credentials, *, administration=False):
    from pymilvus import MilvusClient

    token = credentials.get("token")
    if settings.database in {"cdp_prod", "cdp_dev"} and (
        not token or not token.get_secret_value().strip()
    ):
        raise ConfigurationError("INFRASTRUCTURE_MILVUS_TOKEN_REQUIRED", 422)
    # PyMilvus' shared cache keys on the pinned numeric address, not the
    # authorized TLS name. A shared channel could skip a new name check.
    return MilvusClient(dedicated=True, uri=f"{target.scheme}://{target.numeric_authority}", token=token.get_secret_value() if token else "",
                        db_name="default" if administration else settings.database, timeout=settings.timeout_seconds,
                        **({"secure": True, "server_name": target.host} if target.scheme == "https" else {}))


class PinnedMineruTransport(httpx.AsyncBaseTransport):
    def __init__(self, target):
        self.target = target
        self.transport = httpx.AsyncHTTPTransport(verify=ssl.create_default_context(), trust_env=False)

    async def handle_async_request(self, request):
        target = self.target
        if (request.url.scheme, request.url.host, request.url.port or (443 if target.scheme == "https" else 80)) != (target.scheme, target.host, target.port):
            raise ConfigurationError("INFRASTRUCTURE_MINERU_REQUEST_DENIED", 422)
        request.headers["Host"] = target.authority
        request.extensions["sni_hostname"] = target.host
        request.url = request.url.copy_with(host=target.address)
        return await self.transport.handle_async_request(request)

    async def aclose(self):
        await self.transport.aclose()


active_infrastructure = ContextVar("active_infrastructure", default=None)

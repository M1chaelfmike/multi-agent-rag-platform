"""Managed route dependency admission and streaming-safe client ownership."""

import re
from contextlib import AsyncExitStack

from starlette.responses import JSONResponse

from app.db.bootstrap_runtime import bootstrap_store
from app.schemas.dynamic_configuration import ConfigurationError
from app.services.infrastructure_configuration import operation
from app.services.provider_configuration import provider_operation


def dependencies(method, route):
    if not route.startswith("/api/v1/"):
        return ()
    path = route.removeprefix("/api/v1")
    if path.startswith("/workflows/") and method in {"GET", "POST", "PUT", "DELETE"}:
        return ()  # Metadata only. Resolve approved provider bindings after authentication.
    if method == "POST" and path in {"/auth/login", "/auth/logout"}:
        return ()
    if (method, path) in {
        ("PUT", "/settings/retrieval-defaults"), ("POST", "/settings/retrieval-defaults/restore"),
        ("PUT", "/settings/chunking"), ("POST", "/settings/chunking/restore"),
        ("PUT", "/settings/processing-defaults"), ("POST", "/settings/processing-defaults/restore"),
    }:
        return ()
    if path == "/users" or path.startswith("/users/"):
        return ()
    if (method == "POST" and (path == "/v5/documents" or re.fullmatch(r"/v5/documents/[^/]+/replace", path))):
        return ("minio",)
    if method == "GET" and re.fullmatch(r"/v5/documents/[^/]+/source-versions/[^/]+/content", path):
        return ("minio",)
    if method == "POST" and path == "/v5/retrieval/search":
        return ("milvus",)
    if method == "POST" and (
        path == "/v5/retrieval/console/search"
        or re.fullmatch(r"/v5/documents/[^/]+/retrieval/search", path)
    ):
        return ()  # Only Dense and Hybrid need a Milvus connection.
    if (
        method == "GET" and path == "/v5/retrieval/console/options"
    ) or (
        method == "POST" and path == "/v5/retrieval/console/coverage"
    ):
        return ()
    if path in {"/private-assets", "/knowledge", "/v5/documents", "/v5/tasks"} or path.startswith((
        "/private-assets/", "/knowledge/", "/v5/documents/", "/v5/document-deletions/",
        "/v5/tasks/", "/v5/kb/",
    )):
        return ()
    if path == "/documents/upload":
        return ("minio",)
    if path.startswith("/assets/") or path.endswith("/content"):
        return ("minio",)
    if path.startswith("/batches/"):
        return None if method == "POST" else ()
    if method in {"GET", "HEAD", "OPTIONS"} or path == "/models" or path.startswith((
        "/settings/dynamic-config/", "/settings/infrastructure-runtime/", "/settings/provider-runtime/", "/models/", "/agent/model-profiles",
    )):
        return ()
    if re.fullmatch(r"/knowledge-bases(?:/[^/]+)?(?:/documents/[^/]+)?", path):
        return ()
    if re.fullmatch(r"/documents/[^/]+", path) and method == "PATCH":
        return ()
    if method == "PUT" and re.fullmatch(r"/knowledge-bases/[^/]+/(embedding|reranker)", path):
        return ()  # PostgreSQL binding changes retain their existing model and index checks.
    if method == "POST" and re.fullmatch(r"/knowledge-bases/[^/]+/vector-indexes/compatibility", path):
        return ()
    if re.fullmatch(r"/knowledge-bases/[^/]+/search", path):
        return ()  # The request's retrieval mode determines its required services.
    if re.fullmatch(r"/processing-runs/[^/]+/(?:retry|regenerate-captions)", path):
        return ("minio", "mineru")
    if re.fullmatch(r"/knowledge-bases/[^/]+/(vector-index-jobs|embedding/rebuild)|/vector-index-jobs/[^/]+/retry|/processing-runs/[^/]+/auto-index/[^/]+/retry", path):
        return ("minio", "milvus")
    # YAML previews validate a draft locally. Managed service ownership and
    # authentication are enforced by the settings endpoint.
    if method == "POST" and re.fullmatch(r"/settings/(processing|worker|chunking|retrieval|providers)/preview", path):
        return ()
    if path in {"/settings/connections/database", "/settings/infrastructure/preview"}:
        return ()
    return None


def needs_providers(path):
    # Management and model selection resolve bindings after their identity checks.
    return path.startswith(("/api/v1/knowledge-bases",
                            "/api/v1/retrieval/", "/api/v1/documents/upload",
                            "/api/v1/vector-index-jobs", "/api/v1/processing-runs/"))


class InfrastructureRuntimeMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/v1/") or not bootstrap_store().managed:
            await self.app(scope, receive, send)
            return
        services = dependencies(scope["method"], scope["path"])
        providers = needs_providers(scope["path"])
        if not services and not providers:
            await self.app(scope, receive, send)
            return
        started = False

        async def tracked_send(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            async with AsyncExitStack() as stack:
                if providers:
                    await stack.enter_async_context(provider_operation())
                if services:
                    await stack.enter_async_context(operation(services, verify=scope["method"] not in {"GET", "HEAD"}))
                await self.app(scope, receive, tracked_send)
        except ConfigurationError as exc:
            if started:
                raise
            response = JSONResponse({"detail": {"code": str(exc)}}, status_code=exc.status,
                                    headers={"Cache-Control": "no-store"})
            await response(scope, receive, send)

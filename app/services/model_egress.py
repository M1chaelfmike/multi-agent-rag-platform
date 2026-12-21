"""Server-owned data classification and deployment-owned processing destinations."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from urllib.parse import urlsplit

from sqlalchemy import text

from app.schemas.dynamic_configuration import ConfigurationError

_resource = ContextVar("model_resource", default=None)
_restricted = ContextVar("confidential_content", default=False)
DENIED = "CONFIDENTIAL_TARGET_DENIED"


@contextmanager
def content_scope(*levels):
    # Nested calls, fan-out and retries cannot lower the inherited requirement.
    token = _restricted.set(_restricted.get() or any(level is not False for level in levels))
    try:
        yield
    finally:
        _restricted.reset(token)


def restricted():
    return _restricted.get()


def require_target(provider, endpoint):
    if not restricted():
        return
    base = str(endpoint).rstrip("/")
    targets = {value.strip().rstrip("/") for value in os.getenv("CDP_CONFIDENTIAL_TARGETS", "").split(",")}
    if provider not in {"local", "mineru", "mineru_vlm"} or f"{provider}={base}" not in targets:
        raise ConfigurationError(DENIED, 403)
    url = urlsplit(base)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.query or url.fragment or "%" in url.path or ".." in url.path):
        raise ConfigurationError(DENIED, 403)
    if provider == "local":
        from app.services.provider_transport import destination_policy
        if not destination_policy(provider, base)[1]:
            raise ConfigurationError(DENIED, 403)


def check_query(config):
    # Only the in-process mock and SiliconFlow have a V5 vector-space contract.
    if restricted() and config.provider != "cdp.local.mock":
        from app.services.multi_implementation_retrieval import RetrievalUnavailable
        raise RetrievalUnavailable(DENIED, "保密内容仅允许使用部署授权的本地模型", status=403)


@contextmanager
def worker_resource(factory, document_id):
    token = _resource.set((factory, document_id))
    try:
        yield
    finally:
        _resource.reset(token)


async def recheck_worker():
    """A queued job may be reclassified during parsing, batching or retries."""
    if restricted() or not _resource.get():
        return
    factory, document_id = _resource.get()
    async with factory() as db:
        level = await db.scalar(text("""
            SELECT d.confidential OR EXISTS (
                SELECT 1 FROM v5_document_kb_links l JOIN v5_knowledge_bases k USING(kb_id)
                 WHERE l.document_id=d.document_id AND l.state='active' AND k.confidential
            ) FROM v5_documents d WHERE document_id=:doc AND state='active'
        """), {"doc": document_id})
    if level is not False:
        _restricted.set(True)


async def current_restriction(db, documents, libraries):
    """Re-read contributing resources immediately before sending recalled text."""
    return await db.scalar(text("""
        SELECT EXISTS (
            SELECT 1 FROM unnest(CAST(:docs AS uuid[])) AS requested(id)
            LEFT JOIN v5_documents d ON d.document_id=requested.id AND d.state='active'
            WHERE d.confidential IS DISTINCT FROM false
        ) OR EXISTS (
            SELECT 1 FROM unnest(CAST(:kbs AS uuid[])) AS requested(id)
            LEFT JOIN v5_knowledge_bases k ON k.kb_id=requested.id AND k.state='active'
            WHERE k.confidential IS DISTINCT FROM false
        )
    """), {"docs": list(documents), "kbs": list(libraries)})

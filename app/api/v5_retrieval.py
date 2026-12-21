"""Phase 5 Document Retrieval, Retrieval Console, Freshness & Refresh APIs."""
from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager

from app.schemas.dynamic_configuration import ConfigurationError
from app.services import retrieval_configuration as policy
from app.services.infrastructure_configuration import operation as infrastructure_operation
import os
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.authentication import NO_STORE
from app.api.private_assets import Private, respond
from app.db.bootstrap_runtime import bootstrap_store
from app.schemas.v5_retrieval import (
    BuildEmbeddingsResponse,
    DocumentFreshnessView,
    DocumentRetrievalOptionsResponse,
    DocumentRetrievalSearchRequest,
    DocumentRetrievalSearchResponse,
    EmbeddingRefreshResponse,
    RetrievalConsoleCoverageRequest,
    RetrievalConsoleCoverageResponse,
    RetrievalConsoleOptionsResponse,
    RetrievalConsoleSearchRequest,
    RetrievalConsoleSearchResponse,
)
from app.services.dense_milvus import MilvusDense
from app.services.document_access import (
    DocumentAccessService,
    DocumentContextRequired,
    GlobalDocumentAccessDenied,
)
from app.services.document_management import historical_chunkers
from app.services.document_retrieval import DocumentRetrievalService
from app.services.embedding_freshness import (
    completed_document_stage,
    document_embedding_freshness as compute_embedding_freshness,
)
from app.services.embedding_profile import load_embedding_profile_catalog
from app.services.embedding_refresh import EmbeddingRefreshService
from app.services.infrastructure_clients import active_infrastructure
from app.services.multi_implementation_retrieval import (
    QueryEmbeddingTransport,
    RetrievalUnavailable,
)
from app.services.retrieval_console import RetrievalConsoleService
from app.services.retrieval_runtime import default_query_embedding_transport
from app.services.task_center import TaskAccessDenied, TaskConflict, TaskValidationError


router = APIRouter(prefix="/v5", tags=["V5 Phase 5 Retrieval"])


async def query_embedding_dependency() -> QueryEmbeddingTransport:
    return await default_query_embedding_transport()


async def reranker_transport_dependency():
    return None


QueryTransport = Annotated[
    QueryEmbeddingTransport, Depends(query_embedding_dependency),
]
RerankTransport = Annotated[object | None, Depends(reranker_transport_dependency)]


async def _resolved(value):
    return value


@asynccontextmanager
async def open_milvus_adapter():
    current = active_infrastructure.get()
    if current is not None and "milvus" in current.services:
        adapter = MilvusDense.from_operation(current)
        try:
            yield adapter
        finally:
            adapter.close()
        return
    if bootstrap_store().managed:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "INFRASTRUCTURE_MILVUS_CONTEXT_REQUIRED",
                "message": "Milvus 基础设施上下文尚未就绪",
            },
            headers=NO_STORE,
        )
    uri = os.getenv("CDP_MILVUS_URI", "")
    if not uri:
        raise HTTPException(
            status_code=503,
            detail={"code": "MILVUS_UNAVAILABLE", "message": "Milvus 未配置"},
            headers=NO_STORE,
        )
    database = os.getenv("CDP_V5_DENSE_DATABASE", "cdp_v5_dense_v1")
    adapter = MilvusDense(uri, database, token=os.getenv("CDP_MILVUS_TOKEN", ""))
    try:
        yield adapter
    finally:
        adapter.close()


async def _options(api, operation):
    value = await operation
    async with api.transaction():
        _, settings = await policy.load(api.db)
    return dict(value, modes=settings.modes, defaults=settings.model_dump(exclude={"modes"}))


@asynccontextmanager
async def _adapter(mode):
    async with AsyncExitStack() as stack:
        adapter = None
        if mode != "lexical":
            try:
                current = active_infrastructure.get()
                if bootstrap_store().managed and (current is None or "milvus" not in current.services):
                    await stack.enter_async_context(infrastructure_operation(("milvus",), verify=True))
                adapter = await stack.enter_async_context(open_milvus_adapter())
            except ConfigurationError as exc:
                if mode != "hybrid" or str(exc) not in {
                    "INFRASTRUCTURE_CONNECTION_FAILED", "INFRASTRUCTURE_MILVUS_REQUIRED",
                    "INFRASTRUCTURE_RESOURCE_MISSING",
                }:
                    raise
            except HTTPException as exc:
                if mode != "hybrid" or exc.status_code != 503:
                    raise
        yield adapter


async def authorized_search(api, request, transport, reranker_transport, *, document_id=None):
    """Use the current Private session and typed scope. No caller-provided ACL or plan."""
    async with api.transaction():
        _, settings = await policy.load(api.db)
    options = policy.resolve(settings, request.model_dump(exclude_unset=True))
    async with _adapter(options["mode"]) as adapter:
        args = dict(adapter=adapter, transport=transport, reranker_transport=reranker_transport)
        if isinstance(request, DocumentRetrievalSearchRequest) and document_id is not None:
            return await DocumentRetrievalService(api, **args).search(
                document_id, kb_id=request.kb_id, build_id=request.build_id,
                embedding_id=request.embedding_id, query=request.query, **options)
        if isinstance(request, RetrievalConsoleSearchRequest) and document_id is None:
            return await RetrievalConsoleService(api, **args).search({**request.model_dump(), **options})
        raise TaskValidationError("RETRIEVAL_SCOPE_INVALID")


async def _display_search(api, operation):
    # Only augment the browser response. Workflow selection, ranking and inputs stay unchanged.
    result = await operation
    items = result.get("items", [])
    if items:
        from app.services.document_ai_read import version_titles
        async with api.db.begin():
            await api.authenticate(share=True)
            titles = await version_titles(api.db, items)
        for item in items:
            item["display_title"] = titles.get((item["document_id"], item.get("markdown_id")))
    return result


def _http_error(exc: Exception) -> HTTPException | None:
    if isinstance(exc, ConfigurationError):
        return HTTPException(status_code=exc.status, detail={"code": str(exc)}, headers=NO_STORE)
    if isinstance(exc, RetrievalUnavailable):
        return HTTPException(
            status_code=exc.status,
            detail={"code": exc.code, "message": str(exc)},
            headers=NO_STORE,
        )
    if isinstance(exc, (DocumentContextRequired, TaskValidationError)):
        return HTTPException(
            status_code=400,
            detail={"code": "INVALID_REQUEST", "message": str(exc)},
            headers=NO_STORE,
        )
    if isinstance(exc, (GlobalDocumentAccessDenied, TaskAccessDenied)):
        return HTTPException(
            status_code=403,
            detail={"code": "FORBIDDEN", "message": str(exc)},
            headers=NO_STORE,
        )
    if isinstance(exc, TaskConflict):
        return HTTPException(
            status_code=409,
            detail={"code": str(exc), "message": str(exc)},
            headers=NO_STORE,
        )
    if isinstance(exc, LookupError):
        return HTTPException(
            status_code=404,
            detail={"code": "NOT_FOUND", "message": "资源不存在或无权访问"},
            headers=NO_STORE,
        )
    return None


async def _handle_response(api, operation, *, denial: str, status: int = 200):
    try:
        value = await operation
    except HTTPException:
        raise
    except Exception as exc:
        mapped = _http_error(exc)
        if mapped is not None:
            raise mapped from None
        raise
    return await respond(api, _resolved(value), denial=denial, status=status)


@router.get(
    "/documents/{document_id}/retrieval/options",
    response_model=DocumentRetrievalOptionsResponse,
)
async def document_retrieval_options(
    document_id: UUID,
    api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    service = DocumentRetrievalService(api)
    return await _handle_response(
        api,
        _options(api, service.options(document_id, kb_id=kb_id)),
        denial="documents.retrieval.options",
    )


@router.get(
    "/documents/{document_id}/retrieval/builds/{build_id}/embeddings",
    response_model=BuildEmbeddingsResponse,
)
async def document_build_embeddings(
    document_id: UUID,
    build_id: UUID,
    api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    service = DocumentRetrievalService(api)
    return await _handle_response(
        api,
        service.embeddings(document_id, build_id, kb_id=kb_id),
        denial="documents.retrieval.embeddings",
    )


@router.post(
    "/documents/{document_id}/retrieval/search",
    response_model=DocumentRetrievalSearchResponse,
)
async def document_retrieval_search(
    document_id: UUID,
    request: DocumentRetrievalSearchRequest,
    api: Private,
    transport: QueryTransport,
    reranker_transport: RerankTransport,
):
    return await _handle_response(
        api, _display_search(api, authorized_search(api, request, transport, reranker_transport, document_id=document_id)),
        denial="documents.retrieval.search",
    )


@router.get(
    "/documents/{document_id}/embedding-freshness",
    response_model=DocumentFreshnessView,
)
async def document_embedding_freshness(
    document_id: UUID,
    api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    async def operation():
        async with api.transaction(share_identity=True):
            await DocumentAccessService(api).resolve_document_context(
                document_id, kb_id, action="view",
            )
            catalog = await load_embedding_profile_catalog(api.db)
            names = {
                item.strategy_id: item.display_name
                for item in historical_chunkers()
            }
            result = await compute_embedding_freshness(
                api.db,
                document_id=document_id,
                catalog=catalog,
                strategy_names=names,
            )
            return {
                **result.public(catalog=catalog),
                "current_source_version_id": result.current_source_version_id,
                "completed_stage": await completed_document_stage(api.db, result),
            }
    return await _handle_response(
        api, operation(), denial="documents.embedding_freshness",
    )


@router.post(
    "/documents/{document_id}/embedding-refresh",
    response_model=EmbeddingRefreshResponse,
    status_code=202,
)
async def document_embedding_refresh(
    document_id: UUID,
    api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    service = EmbeddingRefreshService(api)
    return await _handle_response(
        api,
        service.start(document_id, kb_id=kb_id),
        denial="documents.embedding_refresh",
        status=202,
    )


@router.get(
    "/retrieval/console/options",
    response_model=RetrievalConsoleOptionsResponse,
)
async def retrieval_console_options(api: Private):
    service = RetrievalConsoleService(api)
    return await _handle_response(
        api, _options(api, service.options()), denial="retrieval.console.options",
    )


@router.post(
    "/retrieval/console/coverage",
    response_model=RetrievalConsoleCoverageResponse,
)
async def retrieval_console_coverage(
    request: RetrievalConsoleCoverageRequest,
    api: Private,
):
    service = RetrievalConsoleService(api)
    return await _handle_response(
        api,
        service.coverage(request.model_dump()),
        denial="retrieval.console.coverage",
    )


@router.post(
    "/retrieval/console/search",
    response_model=RetrievalConsoleSearchResponse,
)
async def retrieval_console_search(
    request: RetrievalConsoleSearchRequest,
    api: Private,
    transport: QueryTransport,
    reranker_transport: RerankTransport,
):
    return await _handle_response(
        api, _display_search(api, authorized_search(api, request, transport, reranker_transport)),
        denial="retrieval.console.search",
    )

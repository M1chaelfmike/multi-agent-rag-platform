from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import DBAPIError

from app.api.documents import router
from app.core.config import get_config_bundle, get_config_summary, get_settings
from app.api.assets import router as asset_router
from app.api.batch_processing import (
    recover_pending_batches,
    router as batch_processing_router,
)

from app.api.knowledge_bases import router as knowledge_bases_router

from app.api.library_documents import router as library_documents_router, kb_router as kb_documents_router

from app.services.p3_execution_switch import get_execution_mode
from app.api.processing_runs import router as processing_runs_router
from app.api.model_dispatch import router as model_dispatch_router
from app.api.model_calls import router as model_calls_router
from app.api.model_management import router as model_management_router
from app.api.node_model_profiles import router as node_model_profiles_router
from app.api.retrieval_configuration import router as retrieval_configuration_router
from app.api.system_settings import router as system_settings_router
from app.api.studio_lifecycle import router as studio_lifecycle_router
from app.services.model_registry import model_http_lifespan
from app.api.authentication import router as authentication_router
from app.api.users import router as users_router
from app.api.private_assets import router as private_assets_router
from app.api.knowledge import router as knowledge_router
from app.api.chunk_builds import router as chunk_builds_router
from app.api.document_management import router as document_management_router
from app.api.task_center import router as task_center_router
from app.api.v5_retrieval import router as v5_retrieval_router
from app.api.workflows import router as workflows_router
from app.services.workflow.retention import maintenance_loop
from app.services.workflow.host import workflow_host
from app.services.config_history import publish_api_version
from app.api.bootstrap import public_status, router as bootstrap_router
from app.api.dynamic_configuration import processing_router, chunking_router, router as dynamic_configuration_router
from app.api.providers import router as provider_configuration_router
from app.api.infrastructure import router as infrastructure_router
from app.api.infrastructure_runtime import InfrastructureRuntimeMiddleware, dependencies
from app.schemas.dynamic_configuration import ConfigurationError
from app.db.bootstrap_runtime import Runtime, bootstrap_store

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Resume jobs that were queued/running when the previous process stopped.
    # P3-02c: only legacy mode resumes local in-process batches.
    managed = bootstrap_store().managed
    recovered = recover_pending_batches(settings) if not managed and get_execution_mode() == 'legacy' else 0
    if recovered:
        print(f"[Startup] Recovered {recovered} pending Batch job(s)")
    try:
        async with (model_http_lifespan(), publish_api_version(get_config_bundle()),
                    maintenance_loop(app, managed), workflow_host(app)):
            yield
    finally:
        await app.state.database_runtime.close()


app = FastAPI(
    title=settings.APP_NAME,
    version="5.2.4",
    description="Complex Document Processing Service",
    lifespan=lifespan,
)
app.state.database_runtime = Runtime()
app.include_router(model_calls_router, prefix="/api/v1")
app.include_router(bootstrap_router, prefix="/api/v1")
app.include_router(authentication_router, prefix="/api/v1")
app.include_router(users_router, prefix="/api/v1")
app.include_router(private_assets_router, prefix="/api/v1")
app.include_router(knowledge_router, prefix="/api/v1")
app.include_router(processing_router, prefix="/api/v1")
app.include_router(chunking_router, prefix="/api/v1")
app.include_router(chunk_builds_router, prefix="/api/v1")
app.include_router(document_management_router, prefix="/api/v1")
app.include_router(task_center_router, prefix="/api/v1")
app.include_router(v5_retrieval_router, prefix="/api/v1")
app.include_router(workflows_router, prefix="/api/v1")
app.include_router(dynamic_configuration_router, prefix="/api/v1")
app.include_router(provider_configuration_router, prefix="/api/v1")
app.include_router(infrastructure_router, prefix="/api/v1")
app.add_middleware(InfrastructureRuntimeMiddleware)
setup_audit = logging.getLogger("app.bootstrap.audit")


@app.middleware("http")
async def require_database_readiness(request, call_next):
    path = request.url.path
    is_setup = path.startswith("/api/v1/setup/")
    if path.startswith("/api/v1/") and not is_setup and path != "/api/v1/models/admin/session" and bootstrap_store().managed:
        status = await app.state.database_runtime.status()
        if not status["database_ready"]:
            return JSONResponse({"detail": {"code": status.get("code") or status["state"], "state": status["state"]}},
                                status_code=503, headers={"Cache-Control": "no-store"})
        if dependencies(request.method, path) is None:
            return JSONResponse({"detail": {"code": "DEPENDENCIES_PENDING"}}, status_code=503,
                                headers={"Cache-Control": "no-store"})
    response = await call_next(request)
    if is_setup:
        response.headers["Cache-Control"] = "no-store"
        if request.method == "POST" and response.status_code >= 400:
            setup_audit.info("setup_post_rejected status=%s", response.status_code)
    return response


@app.exception_handler(ConfigurationError)
async def infrastructure_error(request, exc):
    return JSONResponse({"detail": {"code": str(exc)}}, status_code=exc.status,
                        headers={"Cache-Control": "no-store"})


@app.exception_handler(DBAPIError)
async def database_error(request, exc):
    if not bootstrap_store().managed:
        raise exc
    app.state.database_runtime.cached = None
    return JSONResponse({"detail": {"code": "DATABASE_CONNECTION_FAILED"}}, status_code=503,
                        headers={"Cache-Control": "no-store"})

app.include_router(
    router,
    prefix="/api/v1",
    tags=["Documents"],
)

app.include_router(
    asset_router,
    prefix="/api/v1",
)

app.include_router(
    batch_processing_router,
    prefix="/api/v1",
)


app.include_router(knowledge_bases_router, prefix="/api/v1", tags=["Knowledge Bases"])


app.include_router(library_documents_router, prefix="/api/v1", tags=["Library Documents"])
app.include_router(kb_documents_router, prefix="/api/v1", tags=["Knowledge Base Documents"])
app.include_router(processing_runs_router, prefix="/api/v1")
app.include_router(model_dispatch_router, prefix="/api/v1")
app.include_router(model_management_router, prefix="/api/v1")
app.include_router(node_model_profiles_router, prefix="/api/v1")
app.include_router(retrieval_configuration_router, prefix="/api/v1")
app.include_router(system_settings_router, prefix="/api/v1")
app.include_router(studio_lifecycle_router, prefix="/api/v1")


class ConsoleFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/ui", ConsoleFiles(directory=Path(__file__).with_name("ui"), html=True), name="console")


class StudioFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if path.startswith("assets/") and response.status_code in (200, 304):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response


studio_dir = Path(__file__).with_name("ui_v2")
if studio_dir.is_dir():
    app.mount("/ui-v2", StudioFiles(directory=studio_dir, html=True), name="studio")


@app.get("/health")
def health_check():
    """Health check endpoint to verify that the service is running."""
    if bootstrap_store().managed:
        return {"status": "ok", "service": "complex-document-processor"}
    summary = get_config_summary(role="api")
    return {
        "status": "ok",
        "service": "complex-document-processor",
        "processing_execution_mode": get_execution_mode(),
        "config": {
            "mode": summary["mode"],
            "schema_version": summary["schema_version"],
            "profile": summary["profile"],
            "shared_config_digest": summary["shared_config_digest"],
        },
    }


@app.get("/ready")
async def readiness():
    status = await app.state.database_runtime.status()
    return JSONResponse(public_status(status), status_code=200 if status["database_ready"] is not False else 503,
                        headers={"Cache-Control": "no-store"})

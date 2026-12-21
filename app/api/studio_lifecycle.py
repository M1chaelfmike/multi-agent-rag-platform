from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.authentication import SystemAdmin
from app.api.model_dispatch import require_console_origin
from app.api.model_management import ManagementRoute
from app.api.task_access import TaskCenterAccess
from app.services.infrastructure_configuration import operation
from app.core.config import Settings, get_settings
from app.db.session import get_database_manager, get_db_session
from app.services.document_lifecycle import deletion_plan, lifecycle_schema_ready
from app.services.operations_observations import operation_summary, recent_model_observations
from app.services.model_registry import registry_observations
from app.services.storage_audit import storage_audit

router = APIRouter(prefix="/studio", tags=["Studio"], route_class=ManagementRoute)


@router.get("/operations")
async def read_operations(actor: SystemAdmin, session: Annotated[AsyncSession, Depends(get_db_session)]):
    return await operation_summary(session)


@router.get("/model-observations")
async def read_model_observations(actor: SystemAdmin, session: Annotated[AsyncSession, Depends(get_db_session)],
                                  settings: Annotated[Settings, Depends(get_settings)],
                                  limit: Annotated[int, Query(ge=1, le=50)] = 20):
    return {"sample_limit": limit, "items": await recent_model_observations(session, settings, limit),
            "api_process_calls": registry_observations()}


@router.get("/documents/{document_id}/deletion-plan")
async def read_deletion_plan(document_id: UUID, session: Annotated[AsyncSession, Depends(get_db_session)],
                             _access: TaskCenterAccess):
    if not await lifecycle_schema_ready(session):
        raise HTTPException(503, "LIFECYCLE_MIGRATION_REQUIRED")
    plan = await deletion_plan(session, document_id)
    if plan is None:
        raise HTTPException(404, "DOCUMENT_NOT_FOUND")
    return plan


@router.get("/storage-audit")
async def read_storage_audit(request: Request, actor: SystemAdmin, settings: Annotated[Settings, Depends(get_settings)],
                             limit: Annotated[int, Query(ge=1, le=25)] = 10):
    require_console_origin(request, settings)
    db = get_database_manager()
    async with db.engine.connect() as conn:
        if not await lifecycle_schema_ready(conn):
            raise HTTPException(503, "LIFECYCLE_MIGRATION_REQUIRED")
    async with operation(("minio", "milvus")) as scoped:
        return await storage_audit(db, scoped, limit)

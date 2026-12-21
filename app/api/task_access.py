"""Fail-closed admission for the legacy Task Center APIs in managed V5."""

from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.authentication import NO_STORE, current_principal
from app.db.bootstrap_runtime import bootstrap_store
from app.db.session import get_db_session
from app.services.authentication import PrincipalContext


Database = Annotated[AsyncSession, Depends(get_db_session)]


async def require_task_center_access(
    request: Request,
    db: Database,
) -> PrincipalContext | None:
    """Keep legacy global Task Center reads restricted while V5 scoping is absent.

    The V4 task tables cannot be mapped safely to V5 document/KB ACLs. Managed V5
    therefore permits only the existing global SUPER_ADMIN view and fails closed
    for every other role until a V5-scoped task contract exists.
    """
    if not bootstrap_store().managed:
        return None
    actor = await current_principal(request, db)
    if actor.role != "SUPER_ADMIN":
        raise HTTPException(
            403,
            "TASK_CENTER_V5_SCOPE_UNAVAILABLE",
            headers=NO_STORE,
        )
    return actor


TaskCenterAccess = Annotated[PrincipalContext | None, Depends(require_task_center_access)]

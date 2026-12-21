"""Authenticated user-management and self-service password APIs."""
import json
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.authentication import NO_STORE, current_principal, session_principal
from app.db.session import get_db_session
from app.schemas.user_admin import (
    ChangePassword,
    ConfidentialPermissionChange,
    ConfidentialPermissionView,
    CreateUser,
    ResetPassword,
    UpdateStatus,
    UpdateUser,
    UserPage,
    UserView,
)
from app.services.authentication import (
    PrincipalContext,
    USER_ROLES,
    USER_STATUSES,
)
from app.services import user_admin
from app.services.user_admin import UserAdminError

router = APIRouter(prefix="/users", tags=["Users"])
Database = Annotated[AsyncSession, Depends(get_db_session)]
Actor = Annotated[PrincipalContext, Depends(current_principal)]


async def _body(request: Request, model):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 8192:
            raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
        raw.extend(chunk)
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError
        return model.model_validate(payload)
    except (ValueError, TypeError, ValidationError):
        # Never echo request payloads: password fields may be present.
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE) from None


def _pagination(request: Request):
    params = request.query_params
    allowed = {"employee_id", "name", "role", "status", "offset", "limit"}
    try:
        if len(params.multi_items()) != len(params) or set(params) - allowed:
            raise ValueError
        offset = int(params.get("offset", "0"))
        limit = int(params.get("limit", "20"))
        if not 0 <= offset <= 2**31 - 1 or not 1 <= limit <= 100:
            raise ValueError
        employee_id = params.get("employee_id") or None
        name = params.get("name") or None
        role = params.get("role") or None
        status = params.get("status") or None
        if employee_id is not None and (len(employee_id) > 80 or any(
                ord(char) < 32 or ord(char) == 127 for char in employee_id)):
            raise ValueError
        if name is not None and (len(name) > 120 or any(
                ord(char) < 32 or ord(char) == 127 for char in name)):
            raise ValueError
        if role is not None and role not in USER_ROLES:
            raise ValueError
        if status is not None and status not in USER_STATUSES:
            raise ValueError
        return dict(employee_id=employee_id, name=name, role=role, status=status,
                    offset=offset, limit=limit)
    except ValueError:
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE) from None


def _failure(error: UserAdminError):
    raise HTTPException(error.status, error.code, headers=NO_STORE)


@router.get("", response_model=UserPage)
async def list_users(request: Request, response: Response, db: Database, actor: Actor):
    response.headers.update(NO_STORE)
    try:
        return await user_admin.list_users(db, actor, **_pagination(request))
    except UserAdminError as error:
        _failure(error)


@router.post("", status_code=201, response_model=UserView)
async def create_user(request: Request, response: Response, db: Database, actor: Actor):
    response.headers.update(NO_STORE)
    payload = await _body(request, CreateUser)
    try:
        return await user_admin.create_user(db, actor, payload)
    except UserAdminError as error:
        _failure(error)


@router.post("/me/password", status_code=204)
async def change_own_password(
    request: Request, db: Database, actor: Annotated[PrincipalContext, Depends(session_principal)],
):
    payload = await _body(request, ChangePassword)
    try:
        await user_admin.change_own_password(db, actor, payload)
    except UserAdminError as error:
        _failure(error)
    return Response(status_code=204, headers=NO_STORE)


@router.get("/{user_id}", response_model=UserView)
async def get_user(user_id: UUID, response: Response, db: Database, actor: Actor):
    response.headers.update(NO_STORE)
    try:
        return await user_admin.get_user(db, actor, user_id)
    except UserAdminError as error:
        _failure(error)


@router.get(
    "/{user_id}/confidential-permission",
    response_model=ConfidentialPermissionView,
)
async def get_confidential_permission(
    user_id: UUID,
    response: Response,
    db: Database,
    actor: Actor,
):
    response.headers.update(NO_STORE)
    try:
        return await user_admin.get_confidential_permission(db, actor, user_id)
    except UserAdminError as error:
        _failure(error)


async def _change_confidential_permission(
    user_id: UUID,
    request: Request,
    response: Response,
    db: AsyncSession,
    actor: PrincipalContext,
    *,
    granted: bool,
):
    response.headers.update(NO_STORE)
    payload = await _body(request, ConfidentialPermissionChange)
    try:
        return await user_admin.set_confidential_permission(
            db,
            actor,
            user_id,
            granted=granted,
            expected=payload.expected_can_view_confidential,
        )
    except UserAdminError as error:
        _failure(error)


@router.post(
    "/{user_id}/confidential-permission/grant",
    response_model=ConfidentialPermissionView,
)
async def grant_confidential_permission(
    user_id: UUID,
    request: Request,
    response: Response,
    db: Database,
    actor: Actor,
):
    return await _change_confidential_permission(
        user_id, request, response, db, actor, granted=True
    )


@router.post(
    "/{user_id}/confidential-permission/revoke",
    response_model=ConfidentialPermissionView,
)
async def revoke_confidential_permission(
    user_id: UUID,
    request: Request,
    response: Response,
    db: Database,
    actor: Actor,
):
    return await _change_confidential_permission(
        user_id, request, response, db, actor, granted=False
    )


@router.patch("/{user_id}", response_model=UserView)
async def update_user(
    user_id: UUID,
    request: Request,
    response: Response,
    db: Database,
    actor: Actor,
):
    response.headers.update(NO_STORE)
    payload = await _body(request, UpdateUser)
    try:
        return await user_admin.update_user(db, actor, user_id, payload)
    except UserAdminError as error:
        _failure(error)


@router.put("/{user_id}/status", response_model=UserView)
async def update_status(
    user_id: UUID,
    request: Request,
    response: Response,
    db: Database,
    actor: Actor,
):
    response.headers.update(NO_STORE)
    payload = await _body(request, UpdateStatus)
    try:
        return await user_admin.update_status(db, actor, user_id, payload)
    except UserAdminError as error:
        _failure(error)


@router.delete("/{user_id}", status_code=204)
async def delete_user(user_id: UUID, db: Database, actor: Actor):
    try:
        await user_admin.delete_user(db, actor, user_id)
    except UserAdminError as error:
        _failure(error)
    return Response(status_code=204, headers=NO_STORE)


@router.post("/{user_id}/reset-password", status_code=204)
async def reset_password(
    user_id: UUID,
    request: Request,
    db: Database,
    actor: Actor,
):
    payload = await _body(request, ResetPassword)
    try:
        await user_admin.reset_password(db, actor, user_id, payload)
    except UserAdminError as error:
        _failure(error)
    return Response(status_code=204, headers=NO_STORE)

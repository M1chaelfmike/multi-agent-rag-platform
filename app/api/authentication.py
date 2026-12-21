"""HTTPS-only business authentication. Management cookies and bearer tokens are unrelated."""
from collections import deque
import json
import logging
from threading import Lock
from time import monotonic
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.identity import IdentitySettings, identity_settings
from app.db.session import get_db_session
from app.schemas.user_admin import SessionView
from app.services.authentication import PrincipalContext, SUBJECT, authenticate, login

COOKIE = "__Host-cdp-identity"
NO_STORE = {"Cache-Control": "no-store"}
router = APIRouter(prefix="/auth", tags=["Authentication"])
Database = Annotated[AsyncSession, Depends(get_db_session)]
Settings = Annotated[IdentitySettings, Depends(identity_settings)]


class LoginWindow:
    """One process, bounded memory. Never key on untrusted forwarded headers."""
    def __init__(self):
        self.entries = deque()
        self.lock = Lock()

    def admit(self, peer, limit):
        with self.lock:
            now = monotonic()
            while self.entries and self.entries[0][0] <= now - 60:
                self.entries.popleft()
            if len(self.entries) >= 256 or sum(addr == peer for _, addr in self.entries) >= limit:
                return False
            self.entries.append((now, peer))
            return True


_window = LoginWindow()


def _check_request(request):
    if request.url.scheme != "https" or request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "ORIGIN_DENIED", headers=NO_STORE)
    if request.method not in {"GET", "HEAD"}:
        origin = f"https://{request.url.netloc}"
        if (request.headers.getlist("origin") != [origin]
                or request.headers.getlist("x-cdp-csrf") != ["1"]):
            raise HTTPException(403, "ORIGIN_DENIED", headers=NO_STORE)


def _unauthorized():
    return HTTPException(401, "AUTHENTICATION_REQUIRED", headers=NO_STORE)


async def session_principal(request: Request, db: Database) -> PrincipalContext:
    _check_request(request)
    actor = await authenticate(db, request.cookies.get(COOKIE, ""), allow_initial=True)
    if not actor:
        # No verified actor FK exists for anonymous or management-only requests.
        logging.getLogger(__name__).warning("resource.authentication.denied method=%s", request.method)
        raise _unauthorized()
    return actor


async def current_principal(request: Request, db: Database) -> PrincipalContext:
    actor = await session_principal(request, db)
    if actor.password_change_required:
        raise HTTPException(403, "PASSWORD_CHANGE_REQUIRED", headers=NO_STORE)
    return actor


Identity = Annotated[PrincipalContext, Depends(current_principal)]


async def require_super_admin(actor: Identity) -> str:
    """System configuration and model administration require a current human SA."""
    if actor.role != "SUPER_ADMIN":
        raise HTTPException(403, "SUPER_ADMIN_REQUIRED", headers=NO_STORE)
    return actor.employee_id or str(actor.principal_id)


SystemAdmin = Annotated[str, Depends(require_super_admin)]


@router.post("/login", status_code=204)
async def sign_in(request: Request, db: Database, settings: Settings):
    _check_request(request)
    if not _window.admit(request.client.host if request.client else "", settings.login_limit):
        raise HTTPException(429, "TRY_LATER", headers=NO_STORE)
    # FastAPI's default validation response can echo the rejected request body.
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise _unauthorized()
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise _unauthorized()
        body.extend(chunk)
    try:
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise _unauthorized()
        keys = set(payload)
        if keys == {"employee_id", "password"}:
            subject, password = payload["employee_id"], payload["password"]
        elif keys == {"subject", "password"}:
            subject, password = payload["subject"], payload["password"]
        else:
            raise _unauthorized()
        if (not isinstance(subject, str) or not SUBJECT.fullmatch(subject)
                or not isinstance(password, str) or not 1 <= len(password) <= 256):
            raise _unauthorized()
        password.encode("utf-8")
    except (ValueError, RecursionError):
        raise _unauthorized() from None
    ttl = None if settings.browser_session_only else settings.session_seconds
    token = await login(db, subject, SecretStr(password), ttl)
    if not token:
        raise _unauthorized()
    response = Response(status_code=204, headers=NO_STORE)
    response.set_cookie(COOKIE, token.get_secret_value(), max_age=ttl,
                        path="/", secure=True, httponly=True, samesite="strict")
    return response


@router.get("/me")
async def me(response: Response, actor: Annotated[PrincipalContext, Depends(current_principal)]):
    response.headers.update(NO_STORE)
    return {"principal_id": actor.principal_id}


@router.get("/session", response_model=SessionView, response_model_exclude_defaults=True)
async def session(
    response: Response,
    actor: Annotated[PrincipalContext, Depends(session_principal)],
):
    response.headers.update(NO_STORE)
    return SessionView(
        principal_id=actor.principal_id,
        employee_id=actor.employee_id,
        name=actor.name,
        role=actor.role,
        can_view_confidential=actor.can_view_confidential,
        password_change_required=actor.password_change_required,
    )


@router.post("/logout", status_code=204)
async def sign_out(request: Request, db: Database):
    _check_request(request)
    if not await authenticate(db, request.cookies.get(COOKIE, ""), logout=True):
        raise _unauthorized()
    response = Response(status_code=204, headers=NO_STORE)
    response.delete_cookie(COOKIE, path="/", secure=True, httponly=True, samesite="strict")
    return response

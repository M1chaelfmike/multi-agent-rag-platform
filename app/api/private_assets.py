"""S2 private originals. Deliberately separate from the inherited /assets routes."""
from hashlib import sha256
import logging
import os
from pathlib import Path
import re
from time import monotonic
from typing import Annotated
from uuid import UUID

import anyio
from fastapi.encoders import jsonable_encoder
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from starlette.responses import JSONResponse

from app.api.authentication import COOKIE, NO_STORE, Database, LoginWindow, current_principal
from app.repositories.assets import Conflict, Hidden
from app.schemas.private_assets import Upload
from app.services.asset_storage import BLOCK, InvalidUpload, LocalOriginals, Unavailable
from app.services.authentication import PrincipalContext
from app.services.authorization import Forbidden
from app.services.private_assets import Assets, Unauthorized

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/private-assets", tags=["Private assets"])
_window = LoginWindow()


def storage():
    # Explicit developer opt-in. No fallback to a legacy upload directory or public bucket.
    allowed = {
        Path(__file__).resolve().parents[2] / ".v5-dev-data",
        Path("/app/bootstrap-data"),
    }
    raw = os.getenv("DATA_DIR", "").strip()
    root = Path(raw) if raw else None
    if os.getenv("CDP_PRIVATE_ORIGINALS") != "local" or root not in allowed:
        raise HTTPException(503, "UNAVAILABLE", headers=NO_STORE)
    return LocalOriginals(root / "private-originals", setting("CDP_PRIVATE_MAX_BYTES", 33554432))


def setting(key, default):
    try:
        result = int(os.getenv(key, default))
        if result < 1 or result > 2**31 - 1:
            raise ValueError
        return result
    except ValueError:
        raise HTTPException(503, "UNAVAILABLE", headers=NO_STORE) from None


def service(request: Request, response: Response, db: Database,
            actor: Annotated[PrincipalContext, Depends(current_principal)],
            store: Annotated[LocalOriginals, Depends(storage)]):
    response.headers.update(NO_STORE)
    return Assets(db, actor, request.cookies.get(COOKIE, ""), store,
                  setting("CDP_PRIVATE_GRACE_SECONDS", 86400))


Private = Annotated[Assets, Depends(service)]


def identifier(raw):
    try:
        return UUID(raw)
    except ValueError:
        raise HTTPException(404, "NOT_FOUND", headers=NO_STORE) from None


def pagination(request, *, search=False, extra=()):
    params = request.query_params
    if not params:
        return {}
    allowed = {"limit", "offset", "q"} if search else {"limit", "offset"}
    allowed |= set(extra)
    try:
        if len(params.multi_items()) != len(params) or set(params) - allowed:
            raise ValueError
        limit, offset = int(params.get("limit", "100")), int(params.get("offset", "0"))
        if not 1 <= limit <= 100 or not 0 <= offset <= 2**31-1 or len(params.get("q", "")) > 255:
            raise ValueError
        result = dict(limit=limit, offset=offset, counted=True)
        if search:
            result["q"] = params.get("q") or None
        return result
    except ValueError:
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE) from None


class ProtectedJSON(JSONResponse):
    def __init__(self, api, result, status):
        super().__init__(jsonable_encoder(result), status_code=status, headers=NO_STORE)
        self.api = api

    async def __call__(self, scope, receive, send):
        started = False
        background = self.background
        self.background = None

        async def deliver():
            nonlocal started
            with anyio.fail_after(4):
                started = True
                await JSONResponse.__call__(self, scope, receive, send)
        try:
            await self.api.handoff(deliver)
        except (Hidden, Unauthorized, SQLAlchemyError, TimeoutError) as error:
            if started:
                raise RuntimeError("Response interrupted") from None
            status = 404 if isinstance(error, Hidden) else 401 if isinstance(error, Unauthorized) else 503
            await denial_event(self.api, "resource.handoff")
            await JSONResponse({"detail": {404: "NOT_FOUND", 401: "AUTHENTICATION_REQUIRED",
                                           503: "UNAVAILABLE"}[status]}, status, headers=NO_STORE)(scope, receive, send)
            return
        if background is not None:
            await background()


async def denial_event(api, denial):
    try:
        await api.deny(denial)
    except (SQLAlchemyError, OSError, TimeoutError, Unauthorized):
        logger.warning("Private request denial audit unavailable")


async def respond(api, operation, *, denial=None, status=200, stream=False):
    try:
        result = await operation
        if result is None:
            raise Hidden
        return result if stream else ProtectedJSON(api, result, status)
    except Forbidden:
        status, code = 403, "FORBIDDEN"
    except Hidden:
        status, code = 404, "NOT_FOUND"
    except Conflict:
        status, code = 409, "REQUEST_CONFLICT"
    except Unauthorized:
        status, code = 401, "AUTHENTICATION_REQUIRED"
    except InvalidUpload:
        status, code = 400, "INVALID_UPLOAD"
    except (SQLAlchemyError, OSError, Unavailable, TimeoutError):
        status, code = 503, "UNAVAILABLE"
    await denial_event(api, denial or "asset." + operation.__name__)
    raise HTTPException(status, code, headers=NO_STORE)


@router.post("", status_code=202)
async def upload(request: Request, api: Private):
    if not _window.admit(str(api.owner), 30):
        raise HTTPException(429, "TRY_LATER", headers=NO_STORE)
    keys = request.headers.getlist("idempotency-key")
    params = request.query_params
    if (len(keys) != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", keys[0])
            or request.headers.get("content-type") != "application/pdf"
            or len(params.multi_items()) != len(params)):
        raise HTTPException(400, "INVALID_UPLOAD", headers=NO_STORE)
    try:
        options = Upload.model_validate(dict(params))
    except (ValidationError, OverflowError):
        raise HTTPException(400, "INVALID_UPLOAD", headers=NO_STORE) from None
    start = monotonic()
    try:
        return await respond(api, api.upload(request.stream(), options, keys[0]), status=202)
    finally:
        # Same minimum response window on first registration, reuse, replay and failures.
        await anyio.sleep(max(0, start + 0.2 - monotonic()))


@router.get("")
async def listing(request: Request, api: Private):
    options = pagination(request, search=True, extra={"kb_id"})
    raw_kb_id = request.query_params.get("kb_id")
    kb_id = None
    if raw_kb_id is not None:
        try:
            kb_id = UUID(raw_kb_id)
        except ValueError:
            raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE) from None
    return await respond(api, api.listing(kb_id=kb_id, **options))


@router.get("/history")
async def history(request: Request, api: Private):
    return await respond(api, api.listing(history=True, **pagination(request)))


@router.get("/history/{batch_id}")
async def receipt(batch_id: str, api: Private):
    return await respond(api, api.listing(history=True, batch_id=identifier(batch_id)))


@router.get("/{asset_id}")
async def inspect(request: Request, asset_id: str, api: Private):
    params = request.query_params
    if len(params.multi_items()) != len(params) or set(params) - {"kb_id"}:
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
    raw_kb_id = params.get("kb_id")
    kb_id = None
    if raw_kb_id is not None:
        try:
            kb_id = UUID(raw_kb_id)
        except ValueError:
            raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE) from None
    return await respond(api, api.inspect(identifier(asset_id), kb_id=kb_id))


@router.post("/{asset_id}/promote")
async def promote(asset_id: str, api: Private):
    return await respond(api, api.inspect(identifier(asset_id), promote=True))


class PrivateDownload(Response):
    def __init__(self, api, asset_id, ticket):
        self.api, self.asset_id, self.ticket = api, asset_id, ticket
        super().__init__(media_type="application/pdf", headers={
            **NO_STORE, "Content-Length": str(ticket[1].size),
            "Content-Disposition": 'attachment; filename="original.pdf"', "X-Content-Type-Options": "nosniff"})

    async def __call__(self, scope, receive, send):
        started = False

        async def deliver():
            nonlocal started
            with anyio.fail_after(4):
                if not started:
                    await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
                    started = True
                await send({"type": "http.response.body", "body": part, "more_body": more})

        try:
            proof = await anyio.to_thread.run_sync(self.api.store.verify, self.ticket[1])
            with proof.path.open("rb") as handle:
                for index, expected in enumerate(proof.blocks):
                    part = await anyio.to_thread.run_sync(handle.read, BLOCK)
                    more = index + 1 < len(proof.blocks)
                    if sha256(part).digest() != expected:
                        raise Unavailable
                    if not await self.api.segment(self.asset_id, self.ticket, deliver):
                        raise Hidden
        except (Hidden, Forbidden, Unauthorized, Unavailable, SQLAlchemyError, OSError, TimeoutError) as error:
            await denial_event(self.api, "asset.segment")
            if started:
                # Abort the transport. Never append a JSON error or send further bytes.
                raise RuntimeError("Download interrupted") from None
            status = 404 if isinstance(error, Hidden) else 401 if isinstance(error, Unauthorized) else 503
            await JSONResponse({"detail": {404: "NOT_FOUND", 401: "AUTHENTICATION_REQUIRED",
                                           503: "UNAVAILABLE"}[status]}, status, headers=NO_STORE)(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.api.release(self.ticket)
                except (SQLAlchemyError, OSError, TimeoutError, Unavailable):
                    logger.warning("Reader release pending lease=%s", self.ticket[0])


@router.get("/{asset_id}/download")
async def download(asset_id: str, api: Private):
    target = identifier(asset_id)
    return PrivateDownload(api, target, await respond(api, api.reader(target), stream=True))

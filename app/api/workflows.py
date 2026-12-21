"""Authenticated experiment routes. SSE only reads committed events."""
import asyncio
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response
from fastapi.responses import StreamingResponse

from app.api.authentication import COOKIE, Database, Identity, NO_STORE
from app.schemas.workflow import Capabilities, Citation, NodeDetail, NodeExecution, Preflight, RunDetail, RunSummary, SourcePage
from app.schemas.workflow import (Event, RunCreate, RunReceipt, Scheme, SchemeCopy, SchemeCreate,
                                  SchemeUpdate, Trial)
from app.services.authorization import Forbidden
from app.services.private_assets import Assets, Unauthorized
from app.services.workflow import configuration
from app.services.workflow.history import History
from app.services.workflow.runtime import Ticket
from app.db.session import get_database_manager
from app.services.workflow.journal import Journal, TERMINAL
from app.services.workflow.store import Store, require_admin


def principal(request: Request, response: Response, actor: Identity, db: Database):
    response.headers.update(NO_STORE)
    # No originals store: this router never hands out files.
    api = Assets(db, actor, request.cookies.get(COOKIE, ""), None)
    require_admin(api)
    return api


Private = Annotated[Assets, Depends(principal)]
router = APIRouter(prefix="/workflows", tags=["Workflow"], dependencies=[Depends(principal)])
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


@asynccontextmanager
async def transaction(api):
    try:
        async with api.transaction(share_identity=True):
            yield
    except (Unauthorized, Forbidden):
        raise HTTPException(403, "WORKFLOW_ACCESS_DENIED", headers=NO_STORE) from None


@router.get("/capabilities", response_model=Capabilities)
async def capabilities(api: Private, request: Request):
    async with transaction(api):
        data = await configuration.capabilities(api.db)
        host = getattr(request.app.state, "workflow_host", None)
        data["executor_available"] = bool(host and host.available)
        return data


@router.get("/sources", response_model=SourcePage)
async def sources(api: Private, kind: Literal["only_kb", "only_documents"],
                  q: Annotated[str, Query(max_length=256)] = "", limit: Limit = 20, offset: Offset = 0):
    from app.services.workflow.tools import source_options
    async with transaction(api):
        return await source_options(api, kind, q, limit, offset)


@router.get("/schemes", response_model=list[Scheme])
async def schemes(api: Private, limit: Limit = 50, offset: Offset = 0):
    async with transaction(api):
        return await Store(api).schemes(limit, offset)


@router.post("/schemes", response_model=Scheme, status_code=201)
async def create(api: Private, body: SchemeCreate):
    async with transaction(api):
        return await Store(api).create(body.name, body.description, body.config.model_dump(mode="json", exclude_unset=True))


@router.get("/schemes/{scheme_id}", response_model=Scheme)
async def get_scheme(api: Private, scheme_id: UUID):
    async with transaction(api):
        return await Store(api).scheme(scheme_id)


@router.put("/schemes/{scheme_id}", response_model=Scheme)
async def update(api: Private, scheme_id: UUID, body: SchemeUpdate):
    async with transaction(api):
        return await Store(api).change(scheme_id, body.row_version, body)


@router.delete("/schemes/{scheme_id}", status_code=204)
async def delete(api: Private, scheme_id: UUID, row_version: Annotated[int, Query(ge=1)]):
    async with transaction(api):
        await Store(api).change(scheme_id, row_version)


@router.post("/schemes/{scheme_id}/copy", response_model=Scheme, status_code=201)
async def copy(api: Private, scheme_id: UUID, body: SchemeCopy):
    async with transaction(api):
        store = Store(api)
        source = await store.scheme(scheme_id, body.row_version, lock=True)
        return await store.create(body.name, source["description"], source["config"], copied_from=scheme_id)


@router.post("/validate", response_model=Preflight)
async def validate(api: Private, body: Trial):
    async with transaction(api):
        return await Store(api).validate(body)


@router.post("/runs", response_model=RunReceipt, status_code=202)
async def enqueue(api: Private, request: Request, body: RunCreate, idempotency_key: Annotated[UUID, Header()]):
    store = Store(api)
    async with transaction(api):
        receipt = await store.enqueue(body, idempotency_key)
    host = getattr(request.app.state, "workflow_host", None)
    if store.created_run and host and host.available:
        host.submit(Ticket(store.created_run, api.actor, api.token, get_database_manager().session_factory))
    return receipt


@router.get("/runs", response_model=list[RunSummary])
async def history(api: Private, limit: Limit = 50, offset: Offset = 0):
    async with transaction(api):
        return await Store(api).history(limit, offset)


@router.get("/runs/{run_id}", response_model=RunDetail)
async def detail(api: Private, run_id: UUID):
    async with transaction(api):
        return await History(api).detail(run_id)


@router.post("/runs/{run_id}/cancel", response_model=RunReceipt)
async def cancel(api: Private, request: Request, run_id: UUID):
    async with transaction(api):
        receipt = await Journal(api).cancel(run_id)
    host = getattr(request.app.state, "workflow_host", None)
    if host and receipt["status"] == "cancelled":
        host.cancel(run_id)
    return receipt


@router.get("/runs/{run_id}/nodes", response_model=list[NodeExecution])
async def nodes(api: Private, run_id: UUID):
    async with transaction(api):
        return await History(api).nodes(run_id)


@router.get("/runs/{run_id}/nodes/{execution_id}", response_model=NodeDetail)
async def node(api: Private, run_id: UUID, execution_id: UUID):
    async with transaction(api):
        return await History(api).nodes(run_id, execution_id)


@router.get("/runs/{run_id}/evidence/{ref}", response_model=Citation)
async def citation(api: Private, run_id: UUID, ref: Annotated[int, Path(ge=1, le=2147483647)]):
    async with transaction(api):
        return await History(api).citation(run_id, ref)


@router.get("/runs/{run_id}/events", response_class=StreamingResponse)
async def events(api: Private, run_id: UUID, after: Offset = 0,
                 last_event_id: Annotated[int | None, Header(ge=0)] = None):
    cursor = max(after, last_event_id or 0)

    async def batch(position):
        async with transaction(api):
            return await History(api).events(run_id, position)

    initial = await batch(cursor)

    async def stream():
        position = cursor
        state, items = initial
        while True:
            for item in items:
                event = Event.model_validate(item)
                position = event.seq
                yield f"id: {position}\nevent: {event.kind}\ndata: {event.model_dump_json()}\n\n"
            if position >= state["last_seq"]:
                if state["status"] in TERMINAL:
                    return
                if not items:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(1)
            try:
                state, items = await batch(position)
            except HTTPException:
                return

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={**NO_STORE, "X-Accel-Buffering": "no"})

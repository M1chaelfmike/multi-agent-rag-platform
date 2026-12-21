"""Protected first-run endpoints. The public status contains no connection details."""

from collections import deque
import logging
from time import monotonic
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import Field, ValidationError

from app.api.model_management import BootstrapOperator
from app.db.bootstrap_runtime import bootstrap_store, check_candidate
from app.db.bootstrap_store import BootstrapError, Candidate


router = APIRouter(prefix="/setup", tags=["PostgreSQL setup"])
audit = logging.getLogger("app.bootstrap.audit")
attempts: deque[float] = deque()


class Initialization(Candidate):
    action: Literal["initialize", "migrate", "reuse"]
    proof: str = Field(pattern=r"^\d{1,12}\.[a-f0-9]{64}$")


async def payload(request: Request, schema):
    now = monotonic()
    while attempts and attempts[0] <= now - 60:
        attempts.popleft()
    if len(attempts) >= 20:
        raise HTTPException(429, "SETUP_RATE_LIMITED", headers={"Retry-After": "60"})
    attempts.append(now)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 8192:
            raise HTTPException(413, "SETUP_REQUEST_TOO_LARGE")
        body.extend(chunk)
    try:
        return schema.model_validate_json(body)
    except ValidationError:
        # FastAPI's default validation response includes the offending input.
        raise HTTPException(422, "SETUP_INPUT_INVALID") from None


def require_open() -> None:
    store = bootstrap_store()
    try:
        if not store.managed or store.load() is not None:
            raise HTTPException(409, "SETUP_LOCKED")
        if store.initializing():
            raise HTTPException(409, "INITIALIZING")
    except (BootstrapError, OSError):
        raise HTTPException(409, "BOOTSTRAP_INVALID") from None


def public_status(state: dict) -> dict:
    # BootstrapGate and readiness probes need lifecycle state, not DB diagnostics.
    return {key: state[key] for key in (
        "state", "source", "configured", "database_ready", "business_ready", "worker_state", "code"
    ) if key in state}


@router.get("/status")
async def status(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return public_status(await request.app.state.database_runtime.status())


@router.get("/database")
async def database(request: Request, response: Response, actor: BootstrapOperator):
    response.headers["Cache-Control"] = "no-store"
    state = await request.app.state.database_runtime.status()
    from app.db.bootstrap_runtime import current_bundle

    connection = current_bundle().database_settings.safe_summary() if state["configured"] else None
    if state.get("code") == "BOOTSTRAP_INVALID":
        connection = None
    return {**state, "connection": connection}


@router.post("/postgres/test")
async def test_connection(request: Request, actor: BootstrapOperator):
    require_open()
    candidate = await payload(request, Candidate)
    result = await check_candidate(candidate)
    audit.info("postgres_test actor=%s state=%s code=%s", actor, result.state, result.code)
    return {**result.public(), "proof": request.app.state.database_runtime.new_proof(candidate, result)}


@router.post("/postgres/initialize")
async def initialize(request: Request, actor: BootstrapOperator):
    require_open()
    selection = await payload(request, Initialization)
    candidate = Candidate(**selection.target.model_dump(), password=selection.password)
    try:
        result = await request.app.state.database_runtime.initialize(candidate, selection.action, selection.proof)
    except BootstrapError as exc:
        code = str(exc)
        audit.warning("postgres_initialize actor=%s action=%s code=%s", actor, selection.action, code)
        status_code = 409 if code in {"SETUP_LOCKED", "INITIALIZING", "DATABASE_RETEST_REQUIRED"} else 503
        raise HTTPException(status_code, code) from None
    audit.info("postgres_initialize actor=%s action=%s state=%s", actor, selection.action, result["state"])
    return result

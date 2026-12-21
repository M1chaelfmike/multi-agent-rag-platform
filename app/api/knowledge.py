"""V5 business IDs only. The S2 dependency supplies current_principal, session and local store."""
import re
from time import monotonic
from uuid import UUID

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.api.authentication import LoginWindow, NO_STORE
from app.api.private_assets import Private, pagination, respond
from app.schemas.knowledge import (
    Admission,
    BatchMembership,
    ChangeGrant,
    CreateKB,
    EditDocument,
    EditKB,
    Member,
    MemberOptions,
    Membership,
    OwnerOptions,
    Revision,
)
from app.services.knowledge import Knowledge
from app.services.grants import Grants
from app.services.processing import Plan, Processing, Unsupported
from app.services.versions import Versions, Preview
from app.schemas.versions import Candidates, History, Manuscript


class ResourceRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def safe(request):
            if request.query_params and self.endpoint not in (
                libraries, documents, owner_options, member_options,
            ):
                raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE) from None

        return safe


router = APIRouter(prefix="/knowledge", tags=["Knowledge"], route_class=ResourceRoute)
_window = LoginWindow()


async def result(api, operation, status=200):
    return await respond(api, operation, denial="knowledge." + operation.__name__, status=status)


def invalid_request():
    raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)


def query_uuid(params, name):
    raw = params.get(name)
    if raw is None:
        return None
    try:
        return UUID(raw)
    except ValueError:
        invalid_request()


def boolean_filter(params, primary, legacy):
    values = [params.get(name) for name in (primary, legacy) if params.get(name) is not None]
    if not values:
        return None
    parsed = []
    for value in values:
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            parsed.append(True)
        elif normalized in {"false", "0"}:
            parsed.append(False)
        else:
            invalid_request()
    if len(set(parsed)) != 1:
        invalid_request()
    return parsed[0]


def library_query(request):
    options = pagination(request, search=True, extra={
        "owner_id", "state", "lifecycle_status", "visibility",
        "confidential", "confidentiality", "owner_status",
    })
    params = request.query_params
    owner_id = query_uuid(params, "owner_id")
    owner_status = params.get("owner_status") or None
    if owner_id is not None and owner_status is not None:
        invalid_request()
    if owner_status is not None and owner_status not in {"deleted", "unknown"}:
        invalid_request()
    state_values = [
        params.get(name) for name in ("lifecycle_status", "state")
        if params.get(name) is not None
    ]
    if len(set(state_values)) > 1:
        invalid_request()
    state = state_values[0] if state_values else None
    if state is not None and state not in {"active", "archived", "deleting", "gone"}:
        invalid_request()
    visibility = params.get("visibility")
    if visibility is not None and visibility not in {"private", "public"}:
        invalid_request()
    confidential = boolean_filter(params, "confidentiality", "confidential")
    filters = {
        "owner_id": owner_id,
        "owner_status": owner_status,
        "state": state,
        "visibility": visibility,
        "confidential": confidential,
    }
    return {**options, **{key: value for key, value in filters.items() if value is not None}}


def document_query(request):
    options = pagination(request, search=True, extra={"file_type"})
    raw = request.query_params.get("file_type")
    if raw is not None:
        normalized = raw.strip().lower()
        if normalized:
            if not re.fullmatch(r"[a-z0-9][a-z0-9._+-]{0,31}", normalized):
                invalid_request()
            options["file_type"] = normalized
    return options


def owner_options_query(request):
    params = request.query_params
    if not params:
        return {}
    if len(params.multi_items()) != len(params) or set(params) - {"q"}:
        invalid_request()
    value = params.get("q", "")
    if len(value) > 255:
        invalid_request()
    return {"q": value.strip() or None}


@router.post("", status_code=201)
async def create(api: Private, body: CreateKB):
    return await result(api, Knowledge(api).create(body), 201)


@router.get("")
async def libraries(request: Request, api: Private):
    return await result(api, Knowledge(api).read(**library_query(request)))


@router.get("/owner-options", response_model=OwnerOptions)
async def owner_options(request: Request, api: Private):
    return await result(api, Knowledge(api).owner_options(**owner_options_query(request)))


@router.get("/{kb_id}")
async def library(api: Private, kb_id: UUID):
    return await result(api, Knowledge(api).read(kb_id))


@router.patch("/{kb_id}")
async def edit(api: Private, kb_id: UUID, body: EditKB):
    return await result(api, Knowledge(api).edit(kb_id, body))


@router.delete("/{kb_id}")
async def remove(api: Private, kb_id: UUID, body: Revision | None = None):
    return await result(api, Knowledge(api).delete(kb_id, body))


@router.post("/{kb_id}/deletions/{deletion_id}/undo")
async def undo_delete(api: Private, kb_id: UUID, deletion_id: UUID):
    return await result(api, Knowledge(api).undo_delete(kb_id, deletion_id))


@router.get("/{kb_id}/members", response_model=list[Member])
async def members(api: Private, kb_id: UUID):
    return await result(api, Knowledge(api).members(kb_id))


@router.get("/{kb_id}/member-options", response_model=MemberOptions)
async def member_options(request: Request, api: Private, kb_id: UUID):
    return await result(api, Knowledge(api).member_options(kb_id, **owner_options_query(request)))


@router.put("/{kb_id}/members/{grantee}")
async def membership(api: Private, kb_id: UUID, grantee: UUID, body: Membership):
    return await result(api, Knowledge(api).members(kb_id, grantee, body))


@router.post("/{kb_id}/members/batch")
async def batch_membership(api: Private, kb_id: UUID, body: BatchMembership):
    return await result(api, Grants(api).batch_membership(kb_id, body))


@router.post("/{kb_id}/members/{grantee}/undo")
async def undo_membership(api: Private, kb_id: UUID, grantee: UUID, body: Revision):
    return await result(
        api,
        Grants(api).membership(kb_id, grantee, body, undo=True),
    )


@router.get("/{kb_id}/documents")
async def documents(request: Request, api: Private, kb_id: UUID):
    return await result(api, Knowledge(api).list_docs(kb_id, **document_query(request)))


@router.get("/{kb_id}/documents/{doc_id}")
async def document(api: Private, kb_id: UUID, doc_id: UUID):
    return await result(api, Knowledge(api).list_docs(kb_id, doc_id))


@router.patch("/{kb_id}/documents/{doc_id}")
async def update(api: Private, kb_id: UUID, doc_id: UUID, body: EditDocument):
    return await result(api, Knowledge(api).change_doc(kb_id, doc_id, body))


@router.delete("/{kb_id}/documents/{doc_id}")
async def remove(api: Private, kb_id: UUID, doc_id: UUID, body: Revision):
    return await result(api, Knowledge(api).change_doc(kb_id, doc_id, body, remove=True))


@router.post("/{kb_id}/documents", status_code=202)
async def admit(request: Request, api: Private, kb_id: UUID, body: Admission):
    if not _window.admit(str(api.owner), 30):
        raise HTTPException(429, "TRY_LATER", headers=NO_STORE)
    keys = request.headers.getlist("idempotency-key")
    if len(keys) != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", keys[0]):
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
    start = monotonic()
    try:
        return await result(api, Knowledge(api).admit(kb_id, body, keys[0]), 202)
    finally:
        await anyio.sleep(max(0, start + 0.2 - monotonic()))


@router.get("/grants/{kind}/{key}")
async def grants(api: Private, kind: str, key: UUID):
    return await result(api, Grants(api).policy(kind, key))


@router.put("/grants/{kind}/{key}/{grantee}")
async def change_grant(api: Private, kind: str, key: UUID, grantee: UUID, body: ChangeGrant):
    return await result(api, Grants(api).policy(kind, key, grantee, body))


_RUNS = "/{kb_id}/documents/{doc_id}/runs"


@router.post(_RUNS, status_code=202)
async def queue(request: Request, api: Private, kb_id: UUID, doc_id: UUID, body: Plan):
    keys = request.headers.getlist("idempotency-key")
    if len(keys) != 1:
        raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
    binding = getattr(request.app.state, "processing_binding", None)

    async def accept():
        try:
            return await Processing(api).accept(kb_id, doc_id, body, keys[0], binding,
                                                getattr(request.app.state, "version_vision", None))
        except Unsupported:
            await api.deny("processing.unsupported")
            raise HTTPException(409, "STAGE_UNAVAILABLE", headers=NO_STORE) from None

    if not _window.admit(str(api.owner), 30):
        raise HTTPException(429, "TRY_LATER", headers=NO_STORE)
    start = monotonic()
    try:
        return await result(api, accept(), 202)
    finally:
        await anyio.sleep(max(0, start + 0.2 - monotonic()))


@router.get(_RUNS + "/{run_id}")
async def run_status(api: Private, kb_id: UUID, doc_id: UUID, run_id: UUID):
    return await result(api, Processing(api).inspect_run(kb_id, doc_id, run_id))


@router.post(_RUNS + "/{run_id}/cancel")
async def cancel(api: Private, kb_id: UUID, doc_id: UUID, run_id: UUID):
    return await result(api, Processing(api).inspect_run(kb_id, doc_id, run_id, cancel=True))


_VERSIONS = "/{kb_id}/documents/{doc_id}/versions"


@router.get(_VERSIONS, response_model=History)
async def versions(api: Private, kb_id: UUID, doc_id: UUID):
    return await result(api, Versions(api).history(kb_id, doc_id))


@router.get(_VERSIONS + "/candidates", response_model=Candidates)
async def candidates(api: Private, kb_id: UUID, doc_id: UUID):
    return await result(api, Versions(api).candidates(kb_id, doc_id))


@router.get(_VERSIONS + "/{version_id}", response_model=Manuscript)
async def manuscript(api: Private, kb_id: UUID, doc_id: UUID, version_id: UUID):
    return await result(api, Versions(api).read(kb_id, doc_id, version_id))


@router.put(_VERSIONS + "/{version_id}/preview", response_model=Manuscript)
async def preview(api: Private, kb_id: UUID, doc_id: UUID, version_id: UUID, body: Preview):
    return await result(api, Versions(api).read(kb_id, doc_id, version_id, body))

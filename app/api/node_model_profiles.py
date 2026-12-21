from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Response

from app.api.model_management import Admin, Config, ManagementRoute
from app.db.session import get_database_manager
from app.services import node_model_profiles as profiles
from app.services.chat_gateway import invocation_observations
from app.services.workflow_manifests import list_workflows

router = APIRouter(route_class=ManagementRoute, tags=["Agent node model profiles"])


@router.get("/agent/workflows")
async def workflows(actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        return {"workflows": [*list_workflows(), *await profiles.legacy_workflows(conn)]}


@router.get("/agent/model-profiles")
async def list_profiles(settings: Config, actor: Admin, response: Response,
                        graph_key: Annotated[str | None, Query(max_length=100)] = None,
                        graph_version: Annotated[str | None, Query(max_length=100)] = None,
                        profile_key: Annotated[str | None, Query(max_length=100)] = None):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        return {"profiles": await profiles.list_profiles(conn, settings, graph_key, graph_version, profile_key)}


@router.post("/agent/model-profiles/validate")
async def validate_profile(payload: profiles.Profile, settings: Config, actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        await profiles.require_workflow_schema(conn)
        return await profiles.validate_profile(conn, settings, payload.model_dump(by_alias=True))


@router.post("/agent/model-profiles", status_code=201)
async def create_profile(payload: profiles.Profile, settings: Config, actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.begin() as conn:
        return await profiles.save_profile(conn, settings, actor, payload)


@router.put("/agent/model-profiles/{profile_id}")
async def update_profile(profile_id: UUID, payload: profiles.Profile, settings: Config, actor: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.begin() as conn:
        return await profiles.save_profile(conn, settings, actor, payload, profile_id)


@router.get("/studio/model-invocations")
async def read_invocations(actor: Admin, response: Response,
                           limit: Annotated[int, Query(ge=1, le=500)] = 50):
    response.headers["Cache-Control"] = "no-store"
    invocations = invocation_observations()
    return {"scope": "current API process; chat gateway including explicit feature verification",
            "sample_count": len(invocations), "items": invocations[:limit]}

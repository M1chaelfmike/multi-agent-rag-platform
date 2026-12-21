"""Read-only Build projections using the V5 document ACL and protected responses."""

import re
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request

from app.api.authentication import NO_STORE
from app.api.private_assets import Private, pagination, respond
from app.repositories.chunk_builds import MAX_PAGE_SIZE
from app.schemas.chunk_builds import BuildView, ChunkPage, StrategyView
from app.services.chunk_builds import ChunkBuildReader
from app.services.chunking.configuration import candidates, fields, load


router = APIRouter(tags=["Chunk builds"])
_BUILDS = "/knowledge/{kb_id}/documents/{doc_id}/chunk-builds"


async def strategy_views(api):
    async with api.transaction():
        _, settings = await load(api.db)
        return [
            StrategyView.model_validate(info, from_attributes=True).model_copy(update={
                "config_fields": {key: {**spec, "default": settings.strategies[info.strategy_id].params[key]}
                                  for key, spec in fields(info).items()},
                "is_default": info.strategy_id == settings.default_strategy,
            }) for info in candidates(settings)
        ]


@router.get("/chunking/strategies", response_model=list[StrategyView])
async def strategies(api: Private):
    return await respond(api, strategy_views(api), denial="chunk.strategies")


@router.get(_BUILDS, response_model=list[BuildView])
async def builds(request: Request, api: Private, kb_id: UUID, doc_id: UUID):
    page = pagination(request)
    return await respond(api, ChunkBuildReader(api).read(kb_id, doc_id, page_size=page.get("limit", 100),
                                                        offset=page.get("offset", 0)), denial="chunk.builds")


@router.get(_BUILDS + "/{build_id}", response_model=BuildView)
async def build_detail(api: Private, kb_id: UUID, doc_id: UUID, build_id: UUID):
    return await respond(api, ChunkBuildReader(api).read(kb_id, doc_id, build_id), denial="chunk.build")


@router.get(_BUILDS + "/{build_id}/chunks", response_model=ChunkPage)
async def chunks(api: Private, kb_id: UUID, doc_id: UUID, build_id: UUID,
                 page_size: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = MAX_PAGE_SIZE,
                 cursor: Annotated[str | None, Query(max_length=52)] = None):
    after = -1
    if cursor is not None:
        match = re.fullmatch(r"([0-9a-f]{32}):(0|[1-9][0-9]{0,18})", cursor)
        if not match or match[1] != build_id.hex or int(match[2]) > 2**63 - 1:
            raise HTTPException(400, "INVALID_REQUEST", headers=NO_STORE)
        after = int(match[2])
    return await respond(api, ChunkBuildReader(api).read(kb_id, doc_id, build_id, after=after, page_size=page_size),
                         denial="chunk.items")

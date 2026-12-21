"""System administration view of persisted provider attempts."""
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.authentication import SystemAdmin
from app.db.session import get_db_session

router = APIRouter(prefix="/model-calls", tags=["models"])
_metrics = """
    count(*) AS requests,
    count(*) FILTER (WHERE success) AS successes,
    round(avg(latency_ms))::bigint AS average_ms,
    sum(input_tokens) FILTER (WHERE NOT estimated) AS input_tokens,
    sum(output_tokens) FILTER (WHERE NOT estimated) AS output_tokens,
    sum(total_tokens) FILTER (WHERE NOT estimated) AS total_tokens,
    count(input_tokens) FILTER (WHERE NOT estimated) AS input_known,
    count(output_tokens) FILTER (WHERE NOT estimated) AS output_known,
    count(total_tokens) FILTER (WHERE NOT estimated) AS total_known
"""
Label = Annotated[str | None, Query(min_length=1, max_length=256)]
Page = Annotated[int, Query(ge=1, le=5000)]


@router.get("")
async def model_calls(actor: SystemAdmin, session: Annotated[AsyncSession, Depends(get_db_session)],
                      start: datetime | None = None, end: datetime | None = None,
                      provider: Label = None, model: Label = None, purpose: Label = None,
                      verification: bool | None = None, success: bool | None = None,
                      page: Page = 1, usage_page: Page = 1,
                      size: Annotated[int, Query(ge=1, le=100)] = 20):
    end = end or datetime.now(timezone.utc)
    start = start or end - timedelta(days=7)
    if not start.tzinfo or not end.tzinfo or not timedelta() < end - start <= timedelta(days=93):
        raise HTTPException(422, "请选择带时区且不超过 93 天的日期范围")
    where = " FROM public.model_calls WHERE called_at >= :start AND called_at < :end"
    params = dict(start=start, end=end, size=size, offset=(page - 1) * size, usage=(usage_page - 1) * size)
    filters = {
        "provider": ("(provider_id = :provider OR provider_name = :provider)", provider),
        "model": ("(model_id = :model OR model_name = :model)", model),
        "purpose": ("purpose = :purpose", purpose),
        "success": ("success = :success", success),
        "verification": ("verification = :verification", verification),
    }
    for key, (predicate, value) in filters.items():
        if value is not None:
            where += " AND " + predicate
            params[key] = value

    async def rows(statement):
        return (await session.execute(text(statement), params)).mappings().all()

    await session.execute(text("SET LOCAL statement_timeout = '8s'"))
    group = "provider_id, model_id, model_name, purpose, verification"
    summary, = await rows(f"SELECT {_metrics}, count(DISTINCT logical_id) AS logical_requests,"
                          f" count(DISTINCT ({group})) AS groups" + where)
    usage = await rows(f"SELECT {group}, max(provider_name) AS provider_name, {_metrics}" + where +
                       f" GROUP BY {group} ORDER BY requests DESC, {group} LIMIT :size OFFSET :usage")
    calls = await rows("""
        SELECT attempt_id, logical_id, batch_id, called_at, actor_id, provider_id, provider_name,
               model_id, model_name, purpose, verification, success, latency_ms, retry_count,
               input_tokens, output_tokens, total_tokens, estimated, job_id, resource_id,
               agent_node_id, error_code
    """ + where + " ORDER BY called_at DESC, attempt_id DESC LIMIT :size OFFSET :offset")
    return {"summary": dict(summary), "usage": list(map(dict, usage)), "items": list(map(dict, calls))}

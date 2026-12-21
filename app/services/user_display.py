"""Read-only display resolution for historical business ownership."""
from collections.abc import Iterable
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.identity import UserAccount

DELETED_ACCOUNT_LABEL = "账号已删除"
UNKNOWN_ACCOUNT_LABEL = "未知账号"
ACCOUNT_NORMAL = "normal"
ACCOUNT_DELETED = "deleted"
ACCOUNT_UNKNOWN = "unknown"


async def resolve_account_presentations(
    db: AsyncSession,
    user_ids: Iterable[UUID | None],
) -> dict[UUID, tuple[str, str]]:
    ids = {user_id for user_id in user_ids if isinstance(user_id, UUID)}
    if not ids:
        return {}
    rows = (await db.execute(
        select(UserAccount.user_id, UserAccount.name, UserAccount.status)
        .where(UserAccount.user_id.in_(ids))
    )).all()
    resolved = {user_id: (UNKNOWN_ACCOUNT_LABEL, ACCOUNT_UNKNOWN) for user_id in ids}
    for user_id, name, status in rows:
        resolved[user_id] = (
            (DELETED_ACCOUNT_LABEL, ACCOUNT_DELETED)
            if status == "DELETED"
            else (name, ACCOUNT_NORMAL)
        )
    return resolved


async def resolve_account_displays(
    db: AsyncSession,
    user_ids: Iterable[UUID | None],
) -> dict[UUID, str]:
    presentations = await resolve_account_presentations(db, user_ids)
    return {user_id: label for user_id, (label, _) in presentations.items()}


async def resolve_account_display(db: AsyncSession, user_id: UUID | None) -> str:
    if not isinstance(user_id, UUID):
        return UNKNOWN_ACCOUNT_LABEL
    return (await resolve_account_displays(db, [user_id])).get(user_id, UNKNOWN_ACCOUNT_LABEL)

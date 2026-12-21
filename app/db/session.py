"""Async SQLAlchemy engine/session management.

No engine is created or connection opened by simply importing this module.
Use one AsyncSession per request or worker task; never share the same session
between concurrently running coroutines.
"""

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db.settings import DatabaseSettings, get_database_settings


class DatabaseManager:
    def __init__(self, settings: DatabaseSettings, *, async_creator=None):
        self.settings = settings
        self.engine: AsyncEngine = create_async_engine(
            settings.build_url(),
            echo=False,
            pool_pre_ping=True,
            pool_size=settings.DATABASE_POOL_SIZE,
            max_overflow=settings.DATABASE_MAX_OVERFLOW,
            pool_timeout=settings.DATABASE_POOL_TIMEOUT_SECONDS,
            connect_args=settings.build_connect_args(),
            **({"async_creator": async_creator, "hide_parameters": True} if async_creator else {}),
        )
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine,
            class_=AsyncSession,
            autoflush=False,
            expire_on_commit=False,
        )

    async def probe(self) -> dict[str, str]:
        """Read-only identity query.  Reject wrong DB/role, never create tables."""
        async with self.engine.connect() as conn:
            values = (
                await conn.execute(
                    text(
                        "SELECT current_database() AS db_name, "
                        "current_user AS role_name, "
                        "current_setting('server_version_num') AS server_version_num"
                    )
                )
            ).mappings().one()
        if values["db_name"] != self.settings.DATABASE_NAME:
            raise RuntimeError("Database identity mismatch; refusing to continue")
        if values["role_name"] != self.settings.DATABASE_USER:
            raise RuntimeError("Database role mismatch; refusing to continue")
        return {
            "database": values["db_name"],
            "role": values["role_name"],
            "server_version_num": values["server_version_num"],
        }

    async def dispose(self) -> None:
        await self.engine.dispose()


@lru_cache(maxsize=1)
def get_database_manager() -> DatabaseManager:
    """Create a pool only when used, outside the first-run test transaction."""
    from app.db.bootstrap_runtime import bootstrap_store, managed_manager

    if bootstrap_store().managed:
        return managed_manager()
    return DatabaseManager(get_database_settings())


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI Depends(get_db_session) for future P1 CRUD endpoints.

    The caller/service is responsible for commit on successful writes.
    Errors cause rollback, and the context manager closes the session.
    """
    async with get_database_manager().session_factory() as session:
        try:
            yield session
        except BaseException:
            await session.rollback()
            raise

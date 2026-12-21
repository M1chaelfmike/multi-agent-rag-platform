"""Alembic async runtime; dedicated document_rag database ONLY.

The shared Docker PostgreSQL server has other project databases. Always verify
both current_database() and current_user before any schema migration.
"""
import asyncio
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config_loader import load_database_config  # noqa: E402
from app.models import Base  # noqa: E402

config = context.config
if config.config_file_name is not None and "connection" not in config.attributes:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata,
                      compare_type=True, include_schemas=False,
                      version_table='alembic_version')
    with context.begin_transaction():
        context.run_migrations()


async def run_online():
    settings = load_database_config().database_settings
    engine = create_async_engine(
        settings.build_url(),
        pool_pre_ping=True,
        connect_args=settings.build_connect_args(),
    )
    try:
        # Explicit transaction: the identity SELECT itself triggers SQLAlchemy
        # autobegin.  engine.connect() would roll back the migration on close.
        # engine.begin() commits identity check + migration together on success.
        async with engine.begin() as connection:
            values = (await connection.execute(text(
                'SELECT current_database() AS db, current_user AS role'
            ))).mappings().one()
            if values['db'] != 'document_rag' or values['role'] != 'cdp_app':
                raise RuntimeError('Unsafe migration target: database or role mismatch')
            await connection.run_sync(do_run_migrations)
    finally:
        await engine.dispose()


def run_offline():
    settings = load_database_config().database_settings
    url = settings.build_url()
    if url.database != 'document_rag' or url.username != 'cdp_app':
        raise RuntimeError('Unsafe migration target')
    context.configure(url=url, target_metadata=target_metadata,
                      literal_binds=True, dialect_opts={'paramstyle': 'named'})
    with context.begin_transaction():
        context.run_migrations()


if "connection" in config.attributes:
    # The bootstrap controller owns the transaction, schema check and advisory lock.
    do_run_migrations(config.attributes["connection"])
elif context.is_offline_mode():
    run_offline()
else:
    asyncio.run(run_online())

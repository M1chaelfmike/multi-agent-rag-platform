"""Explicit one-process Worker CLI (not started by FastAPI).

Preflight is read-only. Execution requires --enable and durable mode in THIS
shell. Only one Worker executes per GPU; --loop peers wait as standbys.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
from uuid import uuid4

import asyncpg
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import configure_logging, get_config_bundle, get_config_summary, get_settings
from app.core.config_loader import validate_role_requirements
from app.db import bootstrap_postgres
from app.db.session import get_database_manager
from app.db.bootstrap_runtime import Runtime, bootstrap_store
from app.db import bootstrap_v5, worker_acl_0045
from app.schemas.dynamic_configuration import ConfigurationError
from app.services.asset_storage import LocalOriginals
from app.services.dynamic_configuration import get_dynamic_configuration
from app.services.dense_milvus import DATABASE as MILVUS_DENSE_DATABASE, MilvusDense
from app.services.document_storage import DocumentBlobStore
from app.services.document_update_worker import DocumentUpdateCoordinator
from app.services.infrastructure_configuration import operation
from app.services.provider_configuration import provider_operation
from app.services.processing_worker import Worker as V5DocumentWorker
from app.services.parse_bundle import LIMIT as BUNDLE_LIMIT
from app.services.p3_execution_switch import get_execution_mode, reconcile_durable_counters_for_run
from app.services.p3_worker_runtime import resolve_heartbeat_interval, worker_once
from app.core.process_identity import identity_alive
from app.services.p3_schema_compatibility import require_lease_schema
from app.services.embedding_rebuilds import embedding_rebuild_once
from app.services.vector_index_jobs import index_job_once
from app.services.auto_index import auto_index_once
from app.services.worker_config_status import publish_worker_config
from app.services.worker_runtime_status import mark_worker_instance_stopped, write_worker_instance_heartbeat
from app.services.config_history import runtime_version

GPU_LOCK_KEY = 420942100321


def stop_requested(args) -> bool:
    stop_file = getattr(args, 'stop_file', None)
    return getattr(args, 'sigterm_received', False) or bool(stop_file and stop_file.exists())


def report_phase(args, phase):
    path = getattr(args, 'state_file', None)
    if path is None or getattr(args, '_last_phase', None) == phase:
        return
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps({'pid': os.getpid(), 'worker_id': args.worker_id,
                                    'phase': phase, 'updated_at': datetime.now(timezone.utc).isoformat()}),
                         encoding='utf-8')
    for attempt in range(20):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.02)
    args._last_phase = phase


async def watch_supervisor(args):
    expected = {'pid': args.supervisor_pid, 'created': args.supervisor_created}
    while True:
        if not identity_alive(expected):
            # Exit the entire worker, including synchronous pipeline threads.
            # Kernel connection closure releases locks; its job lease can expire.
            os._exit(75)
        await asyncio.sleep(0.5)


async def acquire_gpu_guard(connection, args) -> bool:
    waiting = False
    while not stop_requested(args):
        grabbed = (await connection.execute(text(
            'SELECT pg_try_advisory_lock(:key)'
        ), {'key': GPU_LOCK_KEY})).scalar_one()
        await connection.commit()
        if grabbed:
            if stop_requested(args):
                await connection.execute(text('SELECT pg_advisory_unlock(:key)'), {'key': GPU_LOCK_KEY})
                await connection.commit()
                return False
            report_phase(args, 'active')
            print('P3_GPU_GUARD_ACQUIRED=true', flush=True)
            return True
        if not args.loop:
            raise RuntimeError('P3_GPU_WORKER_ALREADY_RUNNING')
        if not waiting:
            report_phase(args, 'standby')
            print('P3_WORKER_STANDBY=true', flush=True)
            waiting = True
        await asyncio.sleep(args.poll_seconds)
    return False


async def _run(args) -> int:
    bundle = get_config_bundle()
    configure_logging(bundle.settings)
    summary = get_config_summary(
        role='worker',
        role_context={
            'worker_id': args.worker_id,
            'lease_seconds': args.lease_seconds,
            'heartbeat_interval_seconds': args.heartbeat_interval_seconds,
            'poll_seconds': args.poll_seconds,
            'retry_delay_seconds': args.retry_delay_seconds,
            'recovery_batch_limit': args.recovery_batch_limit,
        },
    )
    db = get_database_manager()
    await db.probe()
    print('P3_WORKER_PREFLIGHT=true')
    print('P3_EXECUTION_MODE=' + get_execution_mode())
    print('CONFIG_MODE=' + summary['mode'])
    print('CONFIG_SCHEMA_VERSION=' + summary['schema_version'])
    print('CONFIG_PROFILE=' + summary['profile'])
    print('CONFIG_SHARED_DIGEST=' + summary['shared_config_digest'])
    print('WORKER_ENABLED=' + str(bool(args.enable)).lower())
    print('WORKER_ID=' + args.worker_id)
    if not args.enable:
        return 0
    if get_execution_mode() != 'durable':
        raise RuntimeError('Refusing to start Worker unless CDP_P3_EXECUTION_MODE=durable')
    validate_role_requirements(bundle, 'worker')
    async with db.session_factory() as session:
        revision = await require_lease_schema(session)
    settings = get_settings()
    role_settings = summary["role_specific"]
    yaml_worker = bundle.v4_config.processing.worker if bundle.v4_config is not None else None
    version = await asyncio.to_thread(runtime_version, bundle) if yaml_worker is not None and all(
        role_settings[key] == getattr(yaml_worker, key)
        for key in ("lease_seconds", "poll_seconds", "heartbeat_interval_seconds", "retry_delay_seconds", "recovery_batch_limit")
    ) else None
    # One GPU Worker per database/device group. PostgreSQL session-level lock is
    # independent of job transactions; keeps a second Worker from GPU overlap.
    # Advisory key is dedicated to CDP, not a general database-wide lock.
    worker_started_at = datetime.now(timezone.utc).isoformat()
    worker_activity = {'current': 'idle'}
    async with db.engine.connect() as gpu_guard:
        if not await acquire_gpu_guard(gpu_guard, args):
            report_phase(args, 'stopped')
            return 0
        config_status = asyncio.create_task(
            publish_worker_config(
                db,
                revision,
                summary["shared_config_digest"],
                worker_id=args.worker_id,
                data_dir=settings.DATA_DIR,
                role='active',
                activity_getter=lambda: worker_activity['current'],
                started_at=worker_started_at,
                settings_version_id=version,
            )
        )
        try:
            while not stop_requested(args):
                worker_activity['current'] = 'busy'
                result = await worker_once(
                    db=db,
                    settings=settings,
                    worker_id=args.worker_id,
                    lease_seconds=args.lease_seconds,
                    heartbeat_interval_seconds=args.heartbeat_interval_seconds,
                    retry_delay_seconds=args.retry_delay_seconds,
                    recovery_batch_limit=args.recovery_batch_limit,
                    root=ROOT,
                )
                print(f'P3_WORKER_RESULT status={result.status} run_id={result.run_id or "-"} detail={result.details}')
                if result.run_id and result.status != 'LEASE_LOST':
                    from uuid import UUID
                    await reconcile_durable_counters_for_run(UUID(result.run_id))
                if args.once:
                    return 0
                scheduled = await auto_index_once(db, settings)
                if result.status == 'NO_JOBS' or scheduled:
                    if stop_requested(args):
                        break
                    ran_secondary = await embedding_rebuild_once(db, settings) or await index_job_once(db, settings)
                    if not ran_secondary and not scheduled:
                        worker_activity['current'] = 'idle'
                        await asyncio.to_thread(
                            write_worker_instance_heartbeat,
                            data_dir=settings.DATA_DIR,
                            worker_id=args.worker_id,
                            shared_config_digest=summary["shared_config_digest"],
                            role='active',
                            activity='idle',
                            started_at=worker_started_at,
                            settings_version_id=version,
                        )
                        await asyncio.sleep(args.poll_seconds)
            print('P3_WORKER_STOPPED=planned_stop', flush=True)
            return 0
        finally:
            config_status.cancel()
            await asyncio.gather(config_status, return_exceptions=True)
            await asyncio.to_thread(
                mark_worker_instance_stopped,
                data_dir=settings.DATA_DIR,
                worker_id=args.worker_id,
                shared_config_digest=summary["shared_config_digest"],
                started_at=worker_started_at,
            )
            # Unlock explicitly before SQLAlchemy returns the connection to its pool.
            (await gpu_guard.execute(text('SELECT pg_advisory_unlock(:key)'),
                                     {'key': GPU_LOCK_KEY})).scalar_one()
            await gpu_guard.commit()
            report_phase(args, 'stopped')


async def _wait_bootstrap(args) -> int:
    if args.enable:
        bootstrap_store().worker_candidate()  # Fail before entering the Bootstrap wait loop.
    runtime = Runtime()
    settings = get_settings()
    configure_logging(settings)
    started_at = datetime.now(timezone.utc).isoformat()
    previous = None

    try:
        while not stop_requested(args):
            status = await runtime.status(observe_setup=False)
            if args.enable and not status["database_ready"]:
                raise RuntimeError("WORKER_DATABASE_NOT_READY: check Bootstrap and Worker ACL revision")
            phase = "ready" if status["database_ready"] else "waiting_database"
            if phase != previous:
                report_phase(args, phase)
                print(f"P3_BOOTSTRAP state={status['state']} phase={phase}", flush=True)
                previous = phase
            if status["database_ready"]:
                shared_digest = get_config_summary(role="worker")["shared_config_digest"]
                print("V5_DOCUMENT_WORKER_DATABASE_READY=true", flush=True)
                if not args.enable:
                    return 0
                if get_execution_mode() != "durable":
                    raise RuntimeError("Refusing to start Worker unless CDP_P3_EXECUTION_MODE=durable")
                return await _run_v5_document_worker(
                    args, settings, shared_digest, started_at,
                )
            if not args.loop:
                return 0
            await asyncio.sleep(3)
    finally:
        await runtime.close()
    return 0


async def _worker_factory():
    candidate = bootstrap_store().worker_candidate()

    async def connect():
        conn = None
        try:
            conn = await bootstrap_postgres.connect(candidate, candidate.password, command_timeout=120)
            if not await conn.fetchval(
                "SELECT current_user=$1 AND session_user=current_user AND current_database()=$2",
                worker_acl_0045.WORKER, candidate.database,
            ):
                raise RuntimeError
            return conn
        except Exception:
            if conn is not None:
                await conn.close()
            raise RuntimeError("WORKER_CONNECTION_DENIED") from None

    engine = create_async_engine(
        "postgresql+asyncpg://",
        pool_pre_ping=True,
        hide_parameters=True,
        async_creator=connect,
    )
    try:
        async with engine.connect() as conn:
            if not await bootstrap_v5.worker_safe(conn) or (
                await conn.scalar(text("SELECT version_num FROM public.alembic_version"))
            ) != worker_acl_0045.REVISION:
                raise RuntimeError
            if not await conn.scalar(text("""
                SELECT EXISTS (SELECT FROM principals WHERE issuer='internal' AND kind='service'
                  AND status='active' AND subject='mineru-'||replace(principal_id::text,'-',''))
            """)):
                raise RuntimeError
    except Exception:
        await engine.dispose()
        raise RuntimeError("WORKER_STARTUP_DENIED: check login, ACL, revision and internal service") from None
    return engine, async_sessionmaker(
        engine, expire_on_commit=False, autoflush=False,
    )


async def _run_v5_document_worker(
    args, settings, shared_digest: str, started_at: str,
) -> int:
    """Run the S7.8 DocumentUpdateCoordinator through processing_worker.Worker."""
    engine, factory = await _worker_factory()
    originals = LocalOriginals(
        Path(settings.DATA_DIR) / "private-originals", BUNDLE_LIMIT,
    )
    max_bytes = min(
        int(os.getenv("CDP_DOCUMENT_MAX_BYTES", str(64 * 1024 * 1024))),
        256 * 1024 * 1024,
    )
    blobs = DocumentBlobStore.from_settings(originals.root, max_bytes)
    managed = bootstrap_store().managed
    adapter = None
    if not managed:
        milvus_uri = settings.CDP_MILVUS_URI.strip()
        if not milvus_uri:
            await engine.dispose()
            raise RuntimeError("CDP_MILVUS_URI is required for V5 Document Worker")
        adapter = MilvusDense(
            milvus_uri,
            MILVUS_DENSE_DATABASE,
            token=settings.CDP_MILVUS_TOKEN.get_secret_value(),
            batch_size=128,
        )
    lease_seconds = min(max(int(args.lease_seconds), 30), 600)
    coordinator = DocumentUpdateCoordinator(
        factory,
        originals,
        blobs,
        adapter=adapter,
        lease_seconds=lease_seconds,
        embeddings=None,
    )
    worker = V5DocumentWorker(
        factory,
        originals,
        None,
        lease=lease_seconds,
        attempts=4,
        timeout=900,
        document_updates=coordinator,
        p3_enabled=False,
    )
    activity = {"current": "idle"}

    async def publish_heartbeat():
        while True:
            await asyncio.to_thread(
                write_worker_instance_heartbeat,
                data_dir=settings.DATA_DIR,
                worker_id=args.worker_id,
                shared_config_digest=shared_digest,
                role="active",
                activity=activity["current"],
                started_at=started_at,
                dynamic_configuration={"scope": "v5_document_update"},
            )
            await asyncio.sleep(3)

    heartbeat = asyncio.create_task(publish_heartbeat())
    idle_announced = False
    milvus_mode = "dynamic_configuration" if managed else MILVUS_DENSE_DATABASE
    print(
        "V5_DOCUMENT_WORKER_READY=true "
        f"milvus={milvus_mode} source_storage={blobs.backend}",
        flush=True,
    )
    try:
        while not stop_requested(args):
            activity["current"] = "busy"
            handled = await worker.run_once()
            activity["current"] = "idle"
            if args.once:
                return 0
            if handled is False:
                if not idle_announced:
                    print("V5_DOCUMENT_WORKER_IDLE=true", flush=True)
                    idle_announced = True
            else:
                idle_announced = False
            if stop_requested(args):
                break
            await asyncio.sleep(args.poll_seconds)
        return 0
    finally:
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        await asyncio.to_thread(
            mark_worker_instance_stopped,
            data_dir=settings.DATA_DIR,
            worker_id=args.worker_id,
            shared_config_digest=shared_digest,
            started_at=started_at,
        )
        if adapter is not None:
            adapter.close()
        await engine.dispose()


async def _managed_vector_step(db):
    async with db.engine.connect() as conn:
        pending = (await conn.execute(text("""
            SELECT EXISTS (SELECT 1 FROM vector_index_jobs WHERE status IN ('queued','running'))
              OR EXISTS (SELECT 1 FROM knowledge_base_embedding_rebuilds WHERE status IN ('queued','running'))
              OR EXISTS (SELECT 1 FROM auto_index_requests a JOIN processing_runs r ON r.id=a.run_id
                         WHERE a.status IN ('pending','waiting') AND r.status IN ('completed','cancelled') AND a.next_attempt_at <= now())
        """))).scalar_one()
        if not pending or not (await conn.execute(text("SELECT pg_try_advisory_lock(:key)"), {"key": GPU_LOCK_KEY})).scalar_one():
            return
        try:
            async with operation(("minio", "milvus"), verify=True) as scoped:
                await auto_index_once(db, scoped)
                from app.services.model_calls import call_context
                with call_context(manager=db, purpose="embedding_build"):
                    if not await embedding_rebuild_once(db, scoped):
                        await index_job_once(db, scoped)
        finally:
            await conn.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": GPU_LOCK_KEY})


async def _run_with_disposal(args) -> int:
    managed = bootstrap_store().managed
    loop = asyncio.get_running_loop()
    if os.name == 'posix':
        loop.add_signal_handler(signal.SIGTERM, setattr, args, 'sigterm_received', True)
    watcher = (asyncio.create_task(watch_supervisor(args))
               if args.enable and args.supervisor_pid is not None else None)
    try:
        return await (_wait_bootstrap(args) if managed else _run(args))
    finally:
        if os.name == 'posix':
            loop.remove_signal_handler(signal.SIGTERM)
        if watcher:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
        # Avoid returning pooled asyncpg connections after asyncio.run closes.
        if not managed and get_database_manager.cache_info().currsize:
            await get_database_manager().dispose()
            get_database_manager.cache_clear()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--enable', action='store_true', help='Actually run a job (otherwise read-only preflight)')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--once', action='store_true', help='Execute at most one available job')
    g.add_argument('--loop', action='store_true', help='Run until Ctrl+C (one job at a time)')
    p.add_argument('--worker-id', default='cdp-worker-' + uuid4().hex[:12])
    p.add_argument('--lease-seconds', type=int, default=None)
    p.add_argument('--heartbeat-interval-seconds', type=float, default=None)
    p.add_argument('--poll-seconds', type=float, default=None)
    p.add_argument('--retry-delay-seconds', type=int, default=None)
    p.add_argument('--recovery-batch-limit', type=int, default=None)
    p.add_argument('--stop-file', type=Path)
    p.add_argument('--state-file', type=Path)
    p.add_argument('--supervisor-pid', type=int)
    p.add_argument('--supervisor-created')
    args = p.parse_args()
    settings = get_settings()
    if args.lease_seconds is None:
        args.lease_seconds = settings.WORKER_LEASE_SECONDS
    if args.poll_seconds is None:
        args.poll_seconds = settings.WORKER_POLL_SECONDS
    if args.retry_delay_seconds is None:
        args.retry_delay_seconds = settings.WORKER_RETRY_DELAY_SECONDS
    if args.recovery_batch_limit is None:
        args.recovery_batch_limit = settings.WORKER_RECOVERY_BATCH_LIMIT
    if args.enable and not (args.once or args.loop):
        p.error('--enable requires --once or --loop')
    if not (
        30 <= args.lease_seconds <= 3600
        and 0.5 <= args.poll_seconds <= 3600
        and 0 <= args.retry_delay_seconds <= 86400
        and 1 <= args.recovery_batch_limit <= 500
    ):
        p.error('Invalid worker lease/poll/retry/recovery arguments')
    try:
        args.heartbeat_interval_seconds = resolve_heartbeat_interval(
            lease_seconds=args.lease_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            settings=settings,
        )
    except ValueError as exc:
        p.error(str(exc))
    if (args.supervisor_pid is None) != (args.supervisor_created is None):
        p.error('--supervisor-pid and --supervisor-created must be supplied together')
    try:
        return asyncio.run(_run_with_disposal(args))
    except KeyboardInterrupt:
        print('P3_WORKER_STOPPED=keyboard_interrupt')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())

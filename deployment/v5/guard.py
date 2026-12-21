"""Fail closed on every container start, including engine restarts."""
import asyncio
import json
import os
from pathlib import Path
import ssl
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

from sqlalchemy.ext.asyncio import create_async_engine
from app.db import bootstrap_postgres as pg
from app.db.bootstrap_store import BootstrapStore, BootstrapError, V5_APP
from app.services.dynamic_configuration import DynamicConfiguration
from app.schemas.dynamic_configuration import ConfigurationError

DATA = Path("/app/bootstrap-data")
STORE = BootstrapStore(DATA)
HOST = "cdp-v5-prod-postgres-1" if os.getenv("CDP_DEPLOYMENT_TARGET") == "production" else "cdp-v5-dev-postgres-1"
WORKER = "cdp-v5-document-worker"


def require(ok, code):
    if not ok:
        raise BootstrapError(code)


def engine(target, password):
    return create_async_engine("postgresql+asyncpg://", hide_parameters=True,
                               async_creator=lambda: pg.connect(target, password))


def application():
    pair = STORE.load()
    require(pair, "BOOTSTRAP_REQUIRED")
    target, password = pair
    target.require_role(V5_APP)
    require(target.host == HOST, "DATABASE_TARGET_UNSAFE")
    require(not (DATA / "operator").exists(), "REMOVE_RUNTIME_OPERATOR_DIRECTORY")
    return engine(target, password)


async def infrastructure(config):
    from app.services.infrastructure_clients import authorize, owned_resources
    for service in ("minio", "milvus", "mineru"):
        try:
            record = await config.resolve("infrastructure." + service)
            owned_resources(record.settings)
            target = await authorize(service, record.settings.endpoint)
            require(target.port != 18181 and target.host != "cdp-api-1", "V4_DENIED")
            _, stream = await asyncio.wait_for(asyncio.open_connection(target.address, target.port), 3)
            stream.close()
            print(service, "TCP OK, service authorization unverified")
        except (ConfigurationError, BootstrapError) as exc:
            print(service, str(exc))
        except OSError:
            print(service, "UNREACHABLE")


async def preflight(role):
    db = application()
    try:
        status = await pg.inspect_read_only(db)
        print("PostgreSQL", status.server_version, status.revision, status.code or status.state)
        if status.revision and status.revision != "20261220_0045":
            raise BootstrapError("EXPECTED_0045_USE_MAINTENANCE_UPGRADE")
        require(status.state == "DATABASE_READY" and status.server_version // 10000 == 17,
                status.code or "DATABASE_INCOMPATIBLE")
        require(STORE.read_master_key(), "MASTER_KEY_MISSING")
        config = DynamicConfiguration(SimpleNamespace(engine=db), STORE)
        ready = await config.readiness()
        require(ready["state"] == "KEY_READY", "MASTER_KEY_UNBOUND")
        print(V5_APP, "Bootstrap OK, dynamic revisions", ready["revisions"] or "UNCONFIGURED")
        if role == "diagnose":
            await infrastructure(config)
        if role == "worker":
            from scripts.p3_run_worker import _worker_factory
            worker, _ = await _worker_factory()
            await worker.dispose()
            print("cdp_v5_worker OK")
    finally:
        await db.dispose()


def health(role):
    if role == "api":
        ctx = ssl.create_default_context(cafile="/tls/api.crt")
        with urlopen("https://127.0.0.1:28181/health", context=ctx, timeout=3) as response:
            require(json.load(response)["status"] == "ok", "API_UNAVAILABLE")
    else:
        path = DATA / f"state/workers/{WORKER}.json"
        require(path.is_file() and time.time() - path.stat().st_mtime < 30
                and json.loads(path.read_text())["role"] == "active"
                and b"p3_run_worker" in Path("/proc/1/cmdline").read_bytes(), "HEARTBEAT_MISSING")


def diagnostic(error):
    if isinstance(error, (BootstrapError, ConfigurationError)):
        return str(error)
    if str(error).startswith("WORKER_STARTUP_DENIED"):
        return "WORKER_STARTUP_DENIED: verify login, ACL and principal"
    return getattr(error, "code", None) or type(error).__name__


if __name__ == "__main__":
    role = sys.argv[1]
    check = len(sys.argv) > 2 or role == "diagnose"
    delay = 3
    while True:
        try:
            asyncio.run(asyncio.wait_for(preflight(role), 40 if role == "diagnose" else 20))
            if role == "diagnose":
                sys.exit(0)
            if check:
                health(role)
                sys.exit(0)
            break
        except Exception as exc:
            print(role, diagnostic(exc), file=sys.stderr)
            if check:
                sys.exit(1)
            print("Startup blocked. Retry in", delay, "seconds")
            time.sleep(delay)
            delay = min(90, delay * 2)
    args = (["-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "28181",
             "--ssl-certfile", "/tls/api.crt", "--ssl-keyfile", "/tls/api.key"]
            if role == "api" else
            ["scripts/p3_run_worker.py", "--enable", "--loop", "--worker-id", WORKER])
    os.execvp("python", ["python", *args])

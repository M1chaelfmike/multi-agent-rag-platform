"""Unified FastAPI server launcher reading host/port from V4/Legacy config.

Preserves single-worker semantics (in-process legacy batch lock) and validates
role-specific requirements (e.g. DATABASE_PASSWORD in durable mode) before
binding the socket. Never triggers database migrations or real model probes.
"""
from __future__ import annotations

import argparse
import sys

import uvicorn

from app.core.config import configure_logging, get_config_bundle, get_config_summary
from app.core.config_loader import validate_role_requirements
from app.db.bootstrap_runtime import bootstrap_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Override configured APP_HOST")
    parser.add_argument("--port", type=int, help="Override configured APP_PORT")
    args = parser.parse_args(argv)

    bundle = get_config_bundle()
    if not bootstrap_store().managed:
        validate_role_requirements(bundle, "api")
    summary = get_config_summary(role="api")

    configure_logging(bundle.settings)
    log_level_name = str(getattr(bundle.settings, "CDP_LOG_LEVEL", "INFO")).lower()

    host = args.host or bundle.settings.APP_HOST
    port = args.port if args.port is not None else bundle.settings.APP_PORT
    if not (1 <= port <= 65535):
        parser.error("--port must be between 1 and 65535")

    print("CONFIG_MODE=" + summary["mode"], flush=True)
    print("CONFIG_SCHEMA_VERSION=" + summary["schema_version"], flush=True)
    print("CONFIG_PROFILE=" + summary["profile"], flush=True)
    print("CONFIG_SHARED_DIGEST=" + summary["shared_config_digest"], flush=True)
    print(f"API_BIND={host}:{port} EXECUTION_MODE={bundle.execution_mode}", flush=True)

    uvicorn.run("app.main:app", host=host, port=port, workers=1, log_level=log_level_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

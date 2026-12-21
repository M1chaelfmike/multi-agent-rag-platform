"""Offline operator command. Explicit processing document and build UUIDs only."""
import argparse
import asyncio
from uuid import UUID

from app.services.lexical_index import publish
from scripts.p3_run_worker import _worker_factory


async def run(args):
    engine, sessions = await _worker_factory()
    try:
        async with sessions.begin() as db:
            pid = await publish(db, args.doc, args.build, enabled=args.action == "publish")
        print(args.action, pid)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("publish", "unpublish"))
    parser.add_argument("doc", type=UUID)
    parser.add_argument("build", type=UUID)
    asyncio.run(run(parser.parse_args()))

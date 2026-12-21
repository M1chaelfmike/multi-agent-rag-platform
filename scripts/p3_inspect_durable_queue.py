"""Read-only queue preflight, not a scheduler activation or DB migration."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import func, select
from app.db.session import DatabaseManager
from app.db.settings import get_database_settings
from app.models.business import ProcessingRun, UploadBatch


async def inspect(batch: UUID | None):
    db = DatabaseManager(get_database_settings())
    try:
        who = await db.probe()
        print(f'DB_IDENTITY database={who.get("database")} role={who.get("role")}')
        async with db.session_factory() as session:
            counts = (await session.execute(
                select(ProcessingRun.status, func.count(ProcessingRun.id))
                .group_by(ProcessingRun.status)
            )).all()
            print('run_status_counts=' + repr(dict(counts)))
            if batch is not None:
                row = await session.get(UploadBatch, batch)
                print('batch=' + str(batch))
                print('batch_status=' + (row.status if row is not None else 'NOT_FOUND'))
        from app.api import documents
        from app.services import batch_processing_service
        import inspect as ins
        legacy = 'enqueue_batch_processing(' in ins.getsource(documents.upload_documents)
        publisher = 'publish_completed_document(' in ins.getsource(batch_processing_service.run_batch_pipeline)
        print(f'LEGACY_IN_PROCESS_SCHEDULER={str(legacy).lower()}')
        print(f'P2_LIVE_PUBLISH_HOOK_PRESENT={str(publisher).lower()}')
        print('P3_PUBLISHER_LEASE_FENCING_READY=false')
        print('P3_WORKER_ACTIVATED=false')
        print('READ_ONLY=true')
    finally:
        await db.dispose()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', help='optional live batch UUID (32 hex or hyphenated)')
    args = p.parse_args()
    try:
        bid = UUID(args.batch) if args.batch else None
        asyncio.run(inspect(bid))
        return 0
    except Exception as exc:
        print(f'P3_QUEUE_PREFLIGHT_FAILED={type(exc).__name__} {str(exc)[:200]}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

"""P5-02b: preview, explicitly index, or verify one KB-scoped ChunkBuild.

No CLI invocation starts an automatic background job. No vector write without --apply.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.p5_index_preflight import P5CliSettings, load_p5_cli_settings
from app.services.p5_vector_index import index_build, list_knowledge_bases, get_milvus, verify_milvus_rows, load_plan


def VectorSettings() -> P5CliSettings:
    """Compatibility factory backed by the unified V4/Legacy configuration loader."""
    return load_p5_cli_settings()


def safe_error(exc: Exception) -> dict:
    code = str(exc)
    if isinstance(exc, ValueError) and re.fullmatch(r'P5_[A-Z0-9_]{1,85}', code):
        return {'ok': False, 'error_code': code}
    return {'ok': False, 'error_code': 'P5_INDEX_UNEXPECTED_ERROR',
            'error_type': type(exc).__name__}


async def execute(args, settings: P5CliSettings) -> dict:
    from app.db.session import DatabaseManager
    from app.db.settings import get_database_settings

    db = DatabaseManager(get_database_settings())
    try:
        if args.list_kbs:
            await db.probe()
            return {'stage': 'P5-02b', 'knowledge_bases': await list_knowledge_bases(db),
                    'write_actions_performed': False}
        model = args.model or settings.CDP_EMBEDDING_MODEL
        if args.verify:
            plan = await load_plan(db, args.kb_id, args.chunk_build_id, model, args.dim)
            existing = plan['existing_index']
            if (not existing or existing['status'] != 'ready' or
                    existing['chunk_build_id'] != str(args.chunk_build_id)):
                raise ValueError('P5_INDEX_NOT_READY_FOR_VERIFICATION')
            client = get_milvus(args.milvus_uri or settings.CDP_MILVUS_URI,
                                settings.CDP_MILVUS_TOKEN.get_secret_value())
            try:
                metrics = await asyncio.to_thread(verify_milvus_rows, client, plan)
            finally:
                close = getattr(client, 'close', None)
                if callable(close):
                    close()
            return {'stage': 'P5-02b', 'result': 'VERIFIED',
                    'index_id': plan['index_id'], 'chunk_build_id': str(args.chunk_build_id),
                    **metrics, 'write_actions_performed': False}
        result = await index_build(
            db, kb_id=args.kb_id, build_id=args.chunk_build_id, model=model,
            dimension=args.dim, apply=args.apply,
            milvus_uri=args.milvus_uri or settings.CDP_MILVUS_URI,
            milvus_token=settings.CDP_MILVUS_TOKEN.get_secret_value(),
            embedding_base_url=args.embedding_base_url or settings.CDP_EMBEDDING_BASE_URL,
            embedding_api_key=settings.CDP_EMBEDDING_API_KEY.get_secret_value(),
            batch_size=args.batch_size, timeout=args.timeout,
        )
        return {'stage': 'P5-02b', **result,
                'write_actions_performed': bool(args.apply and result['result'] == 'INDEXED')}
    finally:
        await db.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-kbs', action='store_true', help='Read-only KB overview')
    parser.add_argument('--kb-id', type=UUID, help='Existing knowledge base UUID')
    parser.add_argument('--chunk-build-id', type=UUID, help='Completed ChunkBuild UUID')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--apply', action='store_true', help='Explicitly write PostgreSQL metadata and Milvus vectors')
    actions.add_argument('--verify', action='store_true', help='Read-only verify an indexed ChunkBuild in Milvus')
    parser.add_argument('--dim', type=int, default=1024, help='Expected vector dimensions (verified: 1024)')
    parser.add_argument('--model', help='Override Embedding model ID')
    parser.add_argument('--milvus-uri', help='Override Milvus service URL')
    parser.add_argument('--embedding-base-url', help='Override OpenAI-compatible Embedding /v1 URL')
    parser.add_argument('--batch-size', type=int, default=None, help='Texts per model request, 1..16')
    parser.add_argument('--timeout', type=float, default=None, help='Embedding request timeout, 1..600s')
    args = parser.parse_args()
    if args.batch_size is None or args.timeout is None:
        from app.core.config import get_settings
        app_settings = get_settings()
        if args.batch_size is None:
            args.batch_size = app_settings.CDP_EMBEDDING_BATCH_SIZE
        if args.timeout is None:
            args.timeout = app_settings.CDP_EMBEDDING_TIMEOUT_SECONDS
    if not args.list_kbs and (args.kb_id is None or args.chunk_build_id is None):
        parser.error('Provide --kb-id and --chunk-build-id, or --list-kbs')
    if not 1 <= args.dim <= 65536 or not 1 <= args.batch_size <= 16 or not 1 <= args.timeout <= 600:
        parser.error('--dim, --batch-size, or --timeout is out of bounds')
    try:
        report = asyncio.run(execute(args, VectorSettings()))
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({'stage': 'P5-02b', **safe_error(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

"""P5-03 KB-scoped read-only Milvus Top-K retrieval, with PG source hydration."""
from __future__ import annotations
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.services.p5_index_preflight import P5CliSettings, load_p5_cli_settings
from app.services.p5_vector_search import retrieve, load_scope


def SearchSettings() -> P5CliSettings:
    """Compatibility factory backed by the unified V4/Legacy configuration loader."""
    return load_p5_cli_settings()


def public_error(exc: Exception) -> dict:
    msg = str(exc)
    if isinstance(exc, ValueError) and re.fullmatch(r'P5_[A-Z0-9_]{1,85}', msg):
        return {'ok': False, 'error_code': msg}
    return {'ok': False, 'error_code': 'P5_SEARCH_UNEXPECTED_ERROR',
            'error_type': type(exc).__name__}


async def run(args, settings: P5CliSettings) -> dict:
    from app.db.session import DatabaseManager
    from app.db.settings import get_database_settings
    app_settings = get_settings()
    db = DatabaseManager(get_database_settings())
    try:
        if args.inspect_scope:
            await db.probe()
            scope = await load_scope(db, args.kb_id)
            return {'stage':'P5-03', 'result':'SCOPE_INSPECTED',
                    'kb_id':str(args.kb_id), 'ready_index_count':scope['index_count'],
                    'config':scope['config'],
                    'ready_documents': [{'document_id':str(item['document_id']),
                                         'source_file_id':str(item['source_file_id']),
                                         'chunk_build_id':str(item['chunk_build_id']),
                                         'chunk_count':item['chunk_count']}
                                        for item in scope['indexes']],
                    'write_actions_performed':False}
        result = await retrieve(
            db, kb_id=args.kb_id, query=args.query, top_k=args.top_k,
            embedding_base_url=getattr(args, 'embedding_base_url', None) or settings.CDP_EMBEDDING_BASE_URL,
            embedding_api_key=settings.CDP_EMBEDDING_API_KEY.get_secret_value(),
            milvus_uri=getattr(args, 'milvus_uri', None) or settings.CDP_MILVUS_URI,
            milvus_token=settings.CDP_MILVUS_TOKEN.get_secret_value(),
            timeout=args.timeout,
            max_top_k=app_settings.CDP_SEARCH_MAX_FINAL_TOP_K,
            max_query_chars=app_settings.CDP_SEARCH_MAX_QUERY_CHARS,
            model_settings=app_settings)
        if not args.full_text:
            for match in result['matches']:
                match['text_preview'] = match.pop('text')[:args.preview_chars]
        return result
    finally:
        await db.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kb-id', type=UUID, required=True, help='Knowledge base UUID')
    parser.add_argument('--query', help='User query (does not call answer LLM)')
    parser.add_argument('--inspect-scope', action='store_true', help='PG-only ready indexes inspection; no model request')
    parser.add_argument('--top-k', type=int, help='Results, bounded by the configured final Top K limit')
    parser.add_argument('--preview-chars', type=int, default=500, help='Text preview limit, 100..20000')
    parser.add_argument('--full-text', action='store_true', help='Print complete chunk text')
    parser.add_argument('--milvus-uri', help='Override Milvus service URL')
    parser.add_argument('--embedding-base-url', help='Override OpenAI-compatible Embedding /v1 URL')
    parser.add_argument('--timeout', type=float, default=None, help='Embedding timeout 1..600 seconds')
    args = parser.parse_args()
    if not args.inspect_scope and not args.query:
        parser.error('Provide --query, or use --inspect-scope')
    app_settings = get_settings()
    if args.top_k is None:
        args.top_k = app_settings.CDP_SEARCH_FINAL_TOP_K
    if args.timeout is None:
        args.timeout = app_settings.CDP_EMBEDDING_TIMEOUT_SECONDS
    if (not 1 <= args.top_k <= app_settings.CDP_SEARCH_MAX_FINAL_TOP_K
            or not 100 <= args.preview_chars <= 20000 or not 1 <= args.timeout <= 600):
        parser.error('top-k, preview-chars or timeout out of bounds')
    try:
        report = asyncio.run(run(args, SearchSettings()))
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({'stage': 'P5-03', **public_error(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

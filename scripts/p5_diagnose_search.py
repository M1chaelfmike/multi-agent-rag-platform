"""Read-only P5-03 Milvus search-hit diagnostic.

Uses an EXISTING indexed vector to probe the SAME search path as P5-03.
No embedding calls, writes, schema migrations, or full chunk text printed.
"""
from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.services.p5_vector_index import get_milvus, stable_vector_id
from app.services.p5_vector_search import load_scope, build_filter

FIELDS = ['vector_id', 'kb_id', 'source_file_id', 'document_id',
          'index_id', 'chunk_id', 'chunk_index', 'content_sha256']


def _uuid_equal(raw, expected):
    try:
        return UUID(str(raw)) == UUID(str(expected))
    except (ValueError, TypeError, AttributeError):
        return False


def diagnose_hit(hit, index, kb_id):
    """Only safe fields and booleans, no text, vector, or secrets."""
    entity = hit.get('entity') if isinstance(hit, dict) else None
    entity = entity if isinstance(entity, dict) else {}
    n = entity.get('chunk_index')
    hit_id = hit.get('id') if isinstance(hit, dict) else None
    row_id = entity.get('vector_id', hit_id)
    idx_id = entity.get('index_id')
    checks = {
        'hit_id_is_uuid': _uuid_equal(hit_id, hit_id) if hit_id is not None else False,
        'hit_id_matches_entity_vector_id': _uuid_equal(hit_id, row_id),
        'kb_id_matches': _uuid_equal(entity.get('kb_id'), kb_id),
        'index_id_matches': _uuid_equal(idx_id, index['index_id']),
        'document_id_matches': _uuid_equal(entity.get('document_id'), index['document_id']),
        'source_file_id_matches': _uuid_equal(entity.get('source_file_id'), index['source_file_id']),
        'chunk_id_valid_uuid': _uuid_equal(entity.get('chunk_id'), entity.get('chunk_id')) if entity.get('chunk_id') is not None else False,
        'chunk_index_is_python_int': type(n) is int and n >= 0,
        'content_sha256_has_64_chars': isinstance(entity.get('content_sha256'), str) and len(entity['content_sha256']) == 64,
        'distance_is_numeric': type(hit.get('distance')) in (float, int) if isinstance(hit, dict) else False,
    }
    if checks['chunk_index_is_python_int']:
        checks['vector_id_matches_deterministic_id'] = _uuid_equal(row_id, stable_vector_id(index['index_id'], n))
    else:
        checks['vector_id_matches_deterministic_id'] = False
    return {
        'top_level_keys': sorted(hit) if isinstance(hit, dict) else [],
        'entity_keys': sorted(entity),
        'id_type': type(hit_id).__name__,
        'vector_id_type': type(row_id).__name__,
        'chunk_index_type': type(n).__name__,
        'distance_type': type(hit.get('distance')).__name__ if isinstance(hit, dict) else 'missing',
        'checks': checks,
        'failing_checks': [key for key, valid in checks.items() if not valid],
    }


async def run(kb_id):
    from app.db.session import DatabaseManager
    from app.db.settings import get_database_settings
    db = DatabaseManager(get_database_settings())
    client = None
    try:
        scope = await load_scope(db, kb_id)
        if scope['index_count'] != 1:
            return {'result': 'EXPECTED_ONE_READY_INDEX_FOR_DIAGNOSTIC',
                    'ready_index_count': scope['index_count'], 'writes': False}
        index = scope['indexes'][0]
        collection = scope['config']['collection']
        settings = get_settings()
        client = get_milvus(settings.CDP_MILVUS_URI, settings.CDP_MILVUS_TOKEN.get_secret_value())
        filter_query = build_filter(kb_id, [index['index_id']])
        stored = client.query(collection_name=collection, filter=filter_query,
                              output_fields=FIELDS + ['embedding'], limit=1,
                              consistency_level='Strong')
        if not stored:
            return {'result': 'NO_ROWS_IN_MILVUS_QUERY', 'writes': False}
        one = stored[0]
        vec = one.get('embedding')
        if not isinstance(vec, (tuple, list)) or len(vec) != scope['config']['dimension']:
            return {'result': 'STORED_VECTOR_UNREADABLE',
                    'embedding_type': type(vec).__name__,
                    'embedding_dim': len(vec) if isinstance(vec, (list, tuple)) else None,
                    'writes': False}
        result = client.search(collection_name=collection, data=[list(vec)], anns_field='embedding',
                               filter=filter_query, limit=5, output_fields=FIELDS,
                               search_params={'metric_type': 'COSINE', 'params': {}},
                               consistency_level='Strong')
        hits = result[0] if isinstance(result, list) and len(result) == 1 else []
        return {
            'result': 'DIAGNOSED', 'writes': False,
            'kb_id': str(kb_id), 'ready_index_count': scope['index_count'],
            'query_record_keys': sorted(one.keys()),
            'query_record_diagnostic': {
                'stored_primary_key_is_uuid': _uuid_equal(one.get('vector_id'), one.get('vector_id')),
                'stored_index_id_matches_scope': _uuid_equal(one.get('index_id'), index['index_id']),
                'stored_chunk_index_type': type(one.get('chunk_index')).__name__,
                'stored_sha256_has_64_chars': isinstance(one.get('content_sha256'), str) and len(one['content_sha256']) == 64,
            },
            'milvus_search_hit_count': len(hits),
            'search_hits_diagnostic': [diagnose_hit(hit, index, kb_id) for hit in hits],
        }
    finally:
        if client is not None:
            close = getattr(client, 'close', None)
            if callable(close):
                close()
        await db.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kb-id', type=UUID, required=True)
    args = parser.parse_args()
    try:
        data = asyncio.run(run(args.kb_id))
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({'result': 'ERROR', 'error_type': type(exc).__name__,
                          'error_code': str(exc) if isinstance(exc, ValueError) and
                          str(exc).startswith('P5_') else 'P5_SEARCH_DIAGNOSTIC_FAILED'}, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

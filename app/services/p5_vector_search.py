"""P5-03: KB-scoped, read-only retrieval over P5-02b ready indexes.

This is an administrative retrieval service. It does not implement user
identity or API authorization; expose it through an authenticated API only.
"""
from __future__ import annotations

import asyncio
from hashlib import sha256
import math
from time import perf_counter
from typing import Any
from uuid import UUID

from sqlalchemy import bindparam, text

from app.services.p5_vector_index import (
    DB_REVISION, SUPPORTED_REVISIONS, collection_for, embed_texts, get_milvus,
    stable_index_id, stable_vector_id,
)
from app.services.kb_embedding import AGENT_REVISIONS, EMBEDDING_REVISIONS, RETRIEVAL_REVISION, read_binding
from app.services.retrieval_binding import read_reranker
from app.core.config import get_settings
from app.services.markdown_finalizer import without_caption_label
from app.services.model_directory import resolve_locked_model
from app.services.vector_index_jobs import collection_for_snapshot, index_snapshot

MAX_READY_INDEXES = 250
MAX_QUERY_CHARS = 8000
MAX_TOP_K = 20


def validate_query(query: str, top_k: int, *, max_top_k: int = MAX_TOP_K,
                   max_query_chars: int = MAX_QUERY_CHARS) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > max_query_chars:
        raise ValueError('P5_SEARCH_QUERY_INVALID')
    if type(top_k) is not int or not 1 <= top_k <= max_top_k:
        raise ValueError('P5_SEARCH_TOP_K_INVALID')
    return query.strip()


def build_filter(kb_id: UUID, index_ids: list[UUID], *, max_ready_indexes: int = MAX_READY_INDEXES) -> str:
    """Use validated UUIDs only; never interpolate user-supplied query text."""
    if not index_ids or len(index_ids) > max_ready_indexes:
        raise ValueError('P5_SEARCH_SCOPE_INVALID')
    ids = sorted({str(UUID(str(item))) for item in index_ids})
    id_list = ', '.join(f'"{item}"' for item in ids)
    return f'kb_id == "{UUID(str(kb_id))}" && index_id in [{id_list}]'


async def load_scope(db, kb_id: UUID, *, include_retrieval=False,
                     max_ready_indexes: int | None = None) -> dict:
    """Only ready index rows belonging to an active KB and linked document."""
    async with db.engine.connect() as conn:
        if include_retrieval:
            await conn.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'))
        revision = (await conn.execute(text('SELECT version_num FROM alembic_version'))).scalar_one()
        if revision not in SUPPORTED_REVISIONS:
            raise ValueError('P5_SEARCH_MIGRATION_REQUIRED')
        kb_status = (await conn.execute(text('''
            SELECT status FROM knowledge_bases WHERE id=:kb
        '''), {'kb': kb_id})).scalar_one_or_none()
        if kb_status != 'active':
            raise ValueError('P5_SEARCH_KB_NOT_ACTIVE_OR_MISSING')
        configured = revision != DB_REVISION
        explicit_binding = revision in EMBEDDING_REVISIONS
        extra_columns = ', c.config, c.vector_scope_id' if configured else ''
        config_join = 'LEFT JOIN vector_index_model_configs c ON c.index_id=x.id' if configured else ''
        binding_join = ''
        binding_filter = ''
        if explicit_binding:
            extra_columns += ', b.config AS kb_binding'
            binding_join = 'LEFT JOIN knowledge_base_embedding_configs b ON b.kb_id=x.knowledge_base_id'
            binding_filter = "AND (b.config IS NULL OR c.config->>'fingerprint'=b.config->>'fingerprint')"
        rows = (await conn.execute(text(f'''
            SELECT x.id AS index_id, x.document_id, x.source_file_id,
                   x.chunk_build_id, x.collection_name, x.embedding_model,
                   x.embedding_dim, x.chunk_count, sf.sha256 AS pdf_sha256 {extra_columns}
            FROM knowledge_base_vector_indexes x
            {config_join}
            {binding_join}
            JOIN knowledge_base_documents kbd
              ON kbd.kb_id=x.knowledge_base_id AND kbd.document_id=x.document_id
            JOIN documents d ON d.id=x.document_id AND d.source_file_id=x.source_file_id
            JOIN source_files sf ON sf.id=x.source_file_id
            JOIN chunk_builds cb ON cb.id=x.chunk_build_id
              AND cb.document_id=x.document_id AND cb.status='completed'
              AND cb.chunk_count=x.chunk_count
            WHERE x.knowledge_base_id=:kb AND x.status='ready' {binding_filter}
            ORDER BY x.id
        '''), {'kb': kb_id})).mappings().all()
        binding = None
        if explicit_binding:
            binding = rows[0]['kb_binding'] if rows else await read_binding(conn, kb_id)
            if rows and not binding:
                raise ValueError('KB_EMBEDDING_NOT_BOUND')
        ranker = (await read_reranker(conn, kb_id)
                  if include_retrieval and revision in {RETRIEVAL_REVISION, *AGENT_REVISIONS} else None)
    retrieval = {'reranker_model_id': ranker['model_id']} if ranker else {}
    effective_max_ready = (
        max_ready_indexes
        if max_ready_indexes is not None
        else int(getattr(get_settings(), 'CDP_SEARCH_MAX_READY_INDEXES', MAX_READY_INDEXES))
    )
    if len(rows) > effective_max_ready:
        raise ValueError('P5_SEARCH_TOO_MANY_READY_INDEXES')
    records = [dict(row) for row in rows]
    fingerprints = set()
    bound = None
    uses_bound_model = any(row.get('config') is not None for row in records)
    for row in records:
        if row['index_id'] != stable_index_id(kb_id, row['source_file_id']):
            raise ValueError('P5_SEARCH_INDEX_ID_MISMATCH')
        if uses_bound_model:
            snapshot = index_snapshot(get_settings(), row)
            expected_collection = collection_for_snapshot(snapshot)
            if (snapshot['model'], snapshot['dimension']) != (row['embedding_model'], row['embedding_dim']):
                raise ValueError('P5_SEARCH_COLLECTION_CONFIG_MISMATCH')
            if row['config'] is not None:
                bound = snapshot
                row['index_id'] = row['vector_scope_id']
            fingerprints.add(snapshot['fingerprint'])
        else:
            expected_collection = collection_for(row['embedding_model'], row['embedding_dim'])
        if row['collection_name'] != expected_collection:
            raise ValueError('P5_SEARCH_COLLECTION_CONFIG_MISMATCH')
    configs = {(row['collection_name'], row['embedding_model'], row['embedding_dim']) for row in records}
    if len(configs) > 1 or len(fingerprints) > 1:
        # Scores across unrelated embedding spaces must not be mixed without calibration.
        raise ValueError('P5_SEARCH_MIXED_MODELS_UNSUPPORTED')
    if not records:
        return {'kb_id': str(kb_id), 'index_count': 0, 'indexes': [], 'config': None,
                **retrieval,
                **({'model_config': binding} if binding else {})}
    (collection, model, dimension) = next(iter(configs))
    return {'kb_id': str(kb_id), 'index_count': len(records), 'indexes': records,
            **retrieval,
            **({'model_config': binding or bound} if binding or bound is not None else {}),
            **({'explicit_binding': True} if explicit_binding else {}),
            'config': {'collection': collection, 'model': model, 'dimension': dimension}}


def search_milvus(client: Any, *, kb_id: UUID, indexes: list[dict],
                  collection: str, vector: list[float], top_k: int,
                  max_ready_indexes: int = MAX_READY_INDEXES) -> list[dict]:
    has_collection = getattr(client, 'has_collection', None)
    if callable(has_collection) and not has_collection(collection):
        raise ValueError('P5_MILVUS_COLLECTION_NOT_FOUND')
    ids = [x['index_id'] for x in indexes]
    result = client.search(
        collection_name=collection,
        data=[vector],
        anns_field='embedding',
        filter=build_filter(kb_id, ids, max_ready_indexes=max_ready_indexes),
        limit=top_k,
        output_fields=['vector_id', 'kb_id', 'source_file_id', 'document_id',
                       'index_id', 'chunk_id', 'chunk_index', 'content_sha256'],
        search_params={'metric_type': 'COSINE', 'params': {}},
        consistency_level='Strong',
    )
    if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], list):
        raise ValueError('P5_SEARCH_MILVUS_RESULT_INVALID')
    scope = {str(x['index_id']): x for x in indexes}
    hits: list[dict] = []
    seen = set()
    for result_hit in result[0]:
        if not isinstance(result_hit, dict) or not isinstance(result_hit.get('entity'), dict):
            raise ValueError('P5_SEARCH_MILVUS_HIT_INVALID')
        entity = result_hit['entity']
        try:
            # MilvusClient.search may return the primary key under 'vector_id'
            # (the collection's primary field) instead of the generic 'id'.
            # Validate both if present; never silently choose conflicting IDs.
            primary_raw = result_hit.get('id')
            named_raw = result_hit.get('vector_id')
            if primary_raw is None and named_raw is None:
                raise ValueError
            hit_id = str(UUID(str(primary_raw if primary_raw is not None else named_raw)))
            if primary_raw is not None and named_raw is not None:
                if str(UUID(str(named_raw))) != hit_id:
                    raise ValueError
            row_id = str(UUID(str(entity['vector_id']))) if 'vector_id' in entity else hit_id
            idx = str(UUID(str(entity['index_id'])))
            chunk_id = str(UUID(str(entity['chunk_id'])))
            chunk_index = entity['chunk_index']
            score = result_hit['distance']
            if (type(chunk_index) is not int or chunk_index < 0 or
                    type(score) not in (int, float) or not math.isfinite(score)):
                raise ValueError
            match = scope[idx]
            if (hit_id != row_id or row_id != stable_vector_id(UUID(idx), chunk_index) or
                    str(UUID(str(entity['kb_id']))) != str(kb_id) or
                    str(UUID(str(entity['source_file_id']))) != str(match['source_file_id']) or
                    str(UUID(str(entity['document_id']))) != str(match['document_id']) or
                    not isinstance(entity['content_sha256'], str) or
                    len(entity['content_sha256']) != 64):
                raise ValueError
        except (KeyError, ValueError, TypeError):
            raise ValueError('P5_SEARCH_HIT_SCOPE_OR_METADATA_MISMATCH') from None
        if row_id in seen:
            raise ValueError('P5_SEARCH_DUPLICATE_MILVUS_HIT')
        seen.add(row_id)
        hits.append({'vector_id': row_id, 'index_id': idx, 'chunk_id': chunk_id,
                     'chunk_index': chunk_index, 'content_sha256': entity['content_sha256'],
                     'score': float(score)})
    return hits


async def load_chunk_texts(db, kb_id: UUID, hits: list[dict], *, configured: bool = False,
                           indexes: list[dict] | None = None) -> list[dict]:
    if not hits:
        return []
    ids = [UUID(hit['chunk_id']) for hit in hits]
    index_id = 'COALESCE(mc.vector_scope_id,x.id)' if configured else 'x.id'
    config_join = 'LEFT JOIN vector_index_model_configs mc ON mc.index_id=x.id' if configured else ''
    columns = '''c.id AS chunk_id, c.chunk_index, c.chunk_text, c.content_sha256,
                 c.heading_path, c.block_kinds, c.char_count, c.source_start_line,
                 c.source_end_line, c.is_oversized'''
    if indexes is None:
        query = f'''
        SELECT {columns},
               {index_id} AS index_id, x.source_file_id, x.document_id, x.chunk_build_id,
               sf.sha256 AS pdf_sha256
        FROM document_chunks c
        JOIN knowledge_base_vector_indexes x ON x.chunk_build_id=c.chunk_build_id
        {config_join}
        JOIN knowledge_base_documents kbd
          ON kbd.kb_id=x.knowledge_base_id AND kbd.document_id=x.document_id
        JOIN knowledge_bases kb ON kb.id=kbd.kb_id
        JOIN documents d ON d.id=x.document_id AND d.source_file_id=x.source_file_id
        JOIN source_files sf ON sf.id=x.source_file_id
        WHERE x.knowledge_base_id=:kb AND x.status='ready' AND kb.status='active'
          AND c.id IN :chunk_ids
        '''
    else:
        # Use the scopes already used for recall. Their immutable chunks remain
        # readable when a rebuild switches the current index registry mid-query.
        query = f'''
        SELECT {columns}, d.source_file_id, cb.document_id, c.chunk_build_id, sf.sha256 AS pdf_sha256
        FROM document_chunks c
        JOIN chunk_builds cb ON cb.id=c.chunk_build_id AND cb.status='completed'
        JOIN knowledge_base_documents kbd ON kbd.document_id=cb.document_id
        JOIN knowledge_bases kb ON kb.id=kbd.kb_id
        JOIN documents d ON d.id=cb.document_id
        JOIN source_files sf ON sf.id=d.source_file_id
        WHERE kb.id=:kb AND kb.status='active' AND c.id IN :chunk_ids
        '''
    stmt = text(query).bindparams(bindparam('chunk_ids', expanding=True))
    async with db.engine.connect() as conn:
        rows = (await conn.execute(stmt, {'kb': kb_id, 'chunk_ids': ids})).mappings().all()
    if len(rows) != len(ids):
        raise ValueError('P5_SEARCH_CHUNKS_NOT_VISIBLE')
    mapping = {str(r['chunk_id']): dict(r) for r in rows}
    captured = {str(row['chunk_build_id']): row for row in indexes} if indexes is not None else None
    results = []
    for rank, hit in enumerate(hits, 1):
        row = mapping.get(hit['chunk_id'])
        if row is not None and captured is not None:
            source = captured.get(str(row['chunk_build_id']))
            if source is None or any(str(source[key]) != str(row[key])
                                     for key in ('source_file_id', 'document_id', 'pdf_sha256')):
                raise ValueError('P5_SEARCH_CHUNK_INTEGRITY_MISMATCH')
            row['index_id'] = source['index_id']
        if row is None or (str(row['index_id']) != hit['index_id'] or
                           row['chunk_index'] != hit['chunk_index'] or
                           row['content_sha256'] != hit['content_sha256'] or
                           sha256(row['chunk_text'].encode('utf-8')).hexdigest() != hit['content_sha256'] or
                           len(row['chunk_text']) != row['char_count']):
            raise ValueError('P5_SEARCH_CHUNK_INTEGRITY_MISMATCH')
        results.append({
            'rank': rank, 'score': hit['score'], 'vector_id': hit['vector_id'],
            'chunk_id': hit['chunk_id'], 'index_id': hit['index_id'],
            'chunk_build_id': str(row['chunk_build_id']),
            'document_id': str(row['document_id']), 'source_file_id': str(row['source_file_id']),
            'pdf_sha256': row['pdf_sha256'], 'chunk_index': row['chunk_index'],
            'heading_path': row['heading_path'], 'block_kinds': row['block_kinds'],
            'source_start_line': row['source_start_line'], 'source_end_line': row['source_end_line'],
            'is_oversized': row['is_oversized'], 'text': without_caption_label(row['chunk_text']),
        })
    return results


async def retrieve(db, *, kb_id: UUID, query: str, top_k: int,
                   embedding_base_url: str, embedding_api_key: str,
                   milvus_uri: str, milvus_token: str,
                   timeout: float = 90.0, scope: dict | None = None, max_top_k: int = MAX_TOP_K,
                   max_query_chars: int = MAX_QUERY_CHARS,
                   model_settings=None,
                   affected_operation: str = 'vector_search') -> dict:
    query = validate_query(query, top_k, max_top_k=max_top_k, max_query_chars=max_query_chars)
    if not 1 <= timeout <= 600:
        raise ValueError('P5_SEARCH_TIMEOUT_INVALID')
    await db.probe()
    active_settings = model_settings or get_settings()
    max_ready = int(getattr(active_settings, 'CDP_SEARCH_MAX_READY_INDEXES', MAX_READY_INDEXES))
    if scope is None:
        scope = await load_scope(db, kb_id, max_ready_indexes=max_ready)
    if scope['index_count'] == 0:
        return {'stage': 'P5-03', 'kb_id': str(kb_id), 'top_k': top_k,
                'ready_index_count': 0, 'matches': [], 'write_actions_performed': False,
                'result': 'NO_READY_INDEXES'}
    config = scope['config']
    bound = scope.get('model_config')
    retry_options = {'retries': int(getattr(active_settings, 'CDP_EMBEDDING_MAX_RETRIES', 2))}
    if bound:
        async with db.engine.connect() as conn:
            model = await resolve_locked_model(
                conn, active_settings, bound, 'embedding', affected_operation=affected_operation,
            )
        embedding_base_url, embedding_api_key = model.endpoint, model.token.get_secret_value()
        timeout = min(timeout, model.timeout_seconds)
        retry_options['retries'] = model.max_retries
    started = perf_counter()
    vectors = await asyncio.to_thread(
        embed_texts, [query], base_url=embedding_base_url, model=config['model'],
        token=embedding_api_key, dimension=config['dimension'], timeout=timeout, **retry_options)
    embedding_ms = round((perf_counter() - started) * 1000, 2)
    started = perf_counter()
    client = get_milvus(milvus_uri, milvus_token)
    try:
        hits = await asyncio.to_thread(
            search_milvus, client, kb_id=kb_id, indexes=scope['indexes'],
            collection=config['collection'], vector=vectors[0], top_k=top_k,
            max_ready_indexes=max_ready)
    finally:
        close = getattr(client, 'close', None)
        if callable(close):
            close()
    dense_ms = round((perf_counter() - started) * 1000, 2)
    if scope.get('explicit_binding'):
        chunks = await load_chunk_texts(db, kb_id, hits, indexes=scope['indexes'])
    elif bound:
        chunks = await load_chunk_texts(db, kb_id, hits, configured=True)
    else:
        chunks = await load_chunk_texts(db, kb_id, hits)
    return {'stage': 'P5-03', 'kb_id': str(kb_id), 'top_k': top_k,
            'ready_index_count': scope['index_count'], 'collection': config['collection'],
            'embedding_model': config['model'], 'embedding_dim': config['dimension'],
            'matches': chunks, 'result': 'SEARCHED', 'write_actions_performed': False,
            'timings_ms': {'embedding': embedding_ms, 'dense': dense_ms}}

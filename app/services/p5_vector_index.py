"""P5-02b: explicitly requested, KB-scoped idempotent embedding/Milvus publication.

Safety invariants:
- An exact source_file is indexed at most once per KB (DB unique constraint).
- Completed old runs/ChunkBuilds are never deleted or rewritten.
- Publish 'ready' only after all expected Milvus vector IDs are query-verifiable.
- Stable Milvus IDs make partial retries safe; PG advisory lock serializes writers.
- Model/ChunkBuild changes require an explicit future reindex path, not silent overwrite.
"""
from __future__ import annotations

import asyncio
from time import perf_counter
from hashlib import sha256
import math
import re
import time
from typing import Any
from uuid import UUID, NAMESPACE_URL, uuid5

import httpx
from sqlalchemy import text
from app.services.markdown_finalizer import without_caption_label
from app.services.p5_index_preflight import validate_service_uri, verify_chunk_records
from app.services.model_dispatch import vector_schema_ready
from app.services.model_registry import bearer_headers
from app.services.kb_embedding import EMBEDDING_REVISIONS, embedding_schema_ready
from app.services.provider_retry import retry_after


DB_REVISION = '20261124_0004'
SUPPORTED_REVISIONS = {DB_REVISION, '20261124_0005', *EMBEDDING_REVISIONS}
METRIC = 'COSINE'
MAX_INDEX_CHUNKS = 10000


def collection_for(model: str, dimension: int) -> str:
    if not model.strip() or len(model) > 200 or dimension < 1 or dimension > 65536:
        raise ValueError('P5_INDEX_MODEL_OR_DIMENSION_INVALID')
    digest = sha256(f'p5:v1:{model}:{dimension}:{METRIC}'.encode('utf-8')).hexdigest()[:16]
    return f'cdp_vectors_d{dimension}_{digest}'


def stable_index_id(kb_id: UUID, source_id: UUID) -> UUID:
    return uuid5(NAMESPACE_URL, f'cdp:p5:index:v1:{kb_id}:{source_id}')


def stable_vector_id(index_id: UUID, chunk_index: int) -> str:
    if chunk_index < 0:
        raise ValueError('P5_INVALID_CHUNK_INDEX')
    return str(uuid5(NAMESPACE_URL, f'cdp:p5:vector:v1:{index_id}:{chunk_index}'))


def lock_key(index_id: UUID) -> int:
    val = int.from_bytes(sha256(index_id.bytes).digest()[:8], 'big', signed=False)
    return val - (1 << 64) if val >= (1 << 63) else val


def validate_embedding_batch(payload: Any, count: int, dimension: int) -> list[list[float]]:
    if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
        raise ValueError('P5_EMBEDDING_BATCH_FORMAT_INVALID')
    records = payload['data']
    if len(records) != count:
        raise ValueError('P5_EMBEDDING_BATCH_COUNT_MISMATCH')
    vectors: list[list[float] | None] = [None] * count
    for item in records:
        if not isinstance(item, dict) or type(item.get('index')) is not int:
            raise ValueError('P5_EMBEDDING_BATCH_INDEX_INVALID')
        i = item['index']
        if not 0 <= i < count or vectors[i] is not None:
            raise ValueError('P5_EMBEDDING_BATCH_INDEX_INVALID')
        values = item.get('embedding')
        if not isinstance(values, list) or len(values) != dimension:
            raise ValueError('P5_EMBEDDING_BATCH_DIMENSION_MISMATCH')
        try:
            invalid = any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
        except OverflowError:
            invalid = True
        if invalid:
            raise ValueError('P5_EMBEDDING_BATCH_NONFINITE')
        vectors[i] = [float(v) for v in values]
    if any(v is None for v in vectors):
        raise ValueError('P5_EMBEDDING_BATCH_INDEX_GAP')
    return vectors  # type: ignore[return-value]


def embed_texts(texts: list[str] | str, *, base_url: str, model: str, token: str,
                dimension: int, timeout: float, retries: int = 2,
                transport: Any = None) -> list[list[float]]:
    from app.schemas.providers import valid_dashscope_endpoint
    from app.services.model_registry import check_dashscope_response, dashscope_embedding_payload
    from app.services.provider_transport import dashscope_url, model_transport

    # The inherited sync call has a base URL, not a Model. Only the exact
    # official compatible-mode base can opt into this protocol.
    dashscope = valid_dashscope_endpoint(base_url)
    if dashscope:
        if isinstance(texts, str):
            texts = [texts]
        url = dashscope_url(base_url, "embeddings", model)
        payload = dashscope_embedding_payload(model, texts, dimension)
    else:
        base_url = validate_service_uri(base_url, allow_api_path=True)
        url = f"{base_url}/embeddings"
        payload = {"input": texts, "model": model, "encoding_format": "float"}
    if not 1 <= len(texts) <= 16 or any(not isinstance(s, str) or not s.strip() for s in texts):
        raise ValueError('P5_EMBEDDING_INVALID_BATCH')
    if not 1 <= timeout <= 600 or not 0 <= retries <= 4:
        raise ValueError('P5_EMBEDDING_RETRY_CONFIG_INVALID')
    opts: dict[str, Any] = {'timeout': timeout, 'trust_env': False}
    transport = transport or model_transport(base_url, synchronous=True)
    if dashscope and transport is None:
        raise ValueError("PROVIDER_CONFIGURATION_REQUIRED")
    if transport is not None:
        opts['transport'] = transport
    from uuid import uuid4
    from app.services.model_calls import ProviderAttempt, call_context, call_provider
    from app.services.model_egress import require_target
    provider = call_provider()
    require_target(provider, base_url)
    headers = bearer_headers(token)
    with httpx.Client(**opts) as client, call_context(batch_id=str(uuid4()), provider_id=provider, model_name=model):
        for attempt in range(retries + 1):
            delay = min(2 ** attempt, 5)
            try:
                with ProviderAttempt(retry_count=attempt) as observation:
                    response = client.post(url, headers=headers, json=payload)
                    observation.received(response)
                    if response.status_code == 200:
                        data = response.json()
                        observation.usage(data)
                        if dashscope:
                            check_dashscope_response(data)
                        return validate_embedding_batch(data, len(texts), dimension)
                    if response.status_code not in {408, 429, 500, 502, 503, 504}:
                        raise ValueError('P5_EMBEDDING_NON_RETRIABLE_HTTP_ERROR')
                    delay = max(delay, retry_after(response.headers.get("Retry-After")))
            except (httpx.ConnectError, httpx.TimeoutException):
                pass
            except httpx.RequestError:
                raise ValueError('P5_EMBEDDING_UNREACHABLE') from None
            if attempt >= retries or delay > 30:
                raise ValueError('P5_EMBEDDING_TRANSIENT_FAILURE_EXHAUSTED')
            time.sleep(delay)
    raise AssertionError('Unreachable')


async def list_knowledge_bases(db) -> list[dict]:
    async with db.engine.connect() as conn:
        rows = (await conn.execute(text('''
            SELECT kb.id, kb.name, kb.status, COUNT(kbd.document_id) AS document_count
            FROM knowledge_bases kb
            LEFT JOIN knowledge_base_documents kbd ON kbd.kb_id = kb.id
            GROUP BY kb.id, kb.name, kb.status ORDER BY kb.created_at, kb.id
        '''))).mappings().all()
    return [{'id': str(x['id']), 'name': x['name'], 'status': x['status'],
             'document_count': int(x['document_count'])} for x in rows]


async def load_plan(db, kb_id: UUID, build_id: UUID, model: str, dimension: int,
                    *, enforce_legacy_identity: bool = True) -> dict:
    collection = collection_for(model, dimension)
    async with db.engine.connect() as conn:
        version = (await conn.execute(text('SELECT version_num FROM alembic_version'))).scalar_one()
        if version not in SUPPORTED_REVISIONS:
            raise ValueError('P5_INDEX_MIGRATION_REQUIRED')
        row = (await conn.execute(text('''
            SELECT cb.id AS chunk_build_id, cb.document_id, cb.chunk_count,
                   cb.processing_run_id, cb.status AS build_status,
                   sf.id AS source_file_id, sf.sha256 AS pdf_sha256,
                   pr.status AS run_status, kb.status AS kb_status,
                   da.status AS artifact_status, da.verified_at AS artifact_verified_at,
                   da.sha256 AS artifact_sha256, cb.markdown_sha256 AS markdown_sha256
            FROM chunk_builds cb
            JOIN documents d ON d.id=cb.document_id
            JOIN source_files sf ON sf.id=d.source_file_id
            JOIN processing_runs pr ON pr.id=cb.processing_run_id
            JOIN document_artifacts da ON da.id=cb.source_artifact_id
            JOIN knowledge_base_documents kbd ON kbd.document_id=d.id AND kbd.kb_id=:kb
            JOIN knowledge_bases kb ON kb.id=kbd.kb_id
            WHERE cb.id=:build
        '''), {'kb': kb_id, 'build': build_id})).mappings().one_or_none()
        if row is None:
            raise ValueError('P5_KB_DOCUMENT_MEMBERSHIP_OR_BUILD_MISSING')
        if (row['kb_status'] != 'active' or row['build_status'] != 'completed' or
                row['run_status'] != 'completed' or row['artifact_status'] != 'available' or
                row['artifact_verified_at'] is None or row['artifact_sha256'] != row['markdown_sha256']):
            raise ValueError('P5_INDEX_SOURCE_NOT_READY')
        chunk_rows = (await conn.execute(text('''
            SELECT id AS chunk_id,chunk_index,chunk_text,content_sha256,char_count,
                   source_start_line,source_end_line,block_kinds,is_oversized
            FROM document_chunks WHERE chunk_build_id=:build ORDER BY chunk_index
        '''), {'build': build_id})).mappings().all()
        chunk_records = [dict(x) for x in chunk_rows]
        verification = verify_chunk_records(chunk_records, row['chunk_count'])
        idx_id = stable_index_id(kb_id, row['source_file_id'])
        existing = (await conn.execute(text('''
            SELECT id,chunk_build_id,collection_name,embedding_model,
                   embedding_dim,chunk_count,status FROM knowledge_base_vector_indexes
            WHERE knowledge_base_id=:kb AND source_file_id=:source
        '''), {'kb': kb_id, 'source': row['source_file_id']})).mappings().one_or_none()
    if existing and enforce_legacy_identity:
        if (existing['id'] != idx_id or existing['collection_name'] != collection or
            existing['embedding_model'] != model or existing['embedding_dim'] != dimension):
            raise ValueError('P5_EXISTING_INDEX_CONFIG_CONFLICT')
        if existing['chunk_build_id'] != build_id and existing['status'] != 'ready':
            raise ValueError('P5_INCOMPLETE_OTHER_BUILD_REQUIRES_RECOVERY')
    return {
        'kb_id': str(kb_id), 'document_id': str(row['document_id']),
        'source_file_id': str(row['source_file_id']), 'pdf_sha256': row['pdf_sha256'],
        'chunk_build_id_requested': str(build_id), 'chunk_count_requested': len(chunk_records),
        'verified_chunks': verification['ok'], 'embedding_model': model, 'embedding_dim': dimension,
        'collection_name': collection, 'index_id': str(idx_id),
        'existing_index': None if existing is None else {
            'status': existing['status'], 'chunk_build_id': str(existing['chunk_build_id']),
            'chunk_count': existing['chunk_count']},
        '_chunks': chunk_records,
    }


async def mark_index_building(db, plan: dict) -> None:
    async with db.engine.begin() as conn:
        # Race-safe first publication; retries retain the initial ChunkBuild identity.
        await conn.execute(text('''
            INSERT INTO knowledge_base_vector_indexes
                (id,knowledge_base_id,source_file_id,document_id,chunk_build_id,
                 collection_name,embedding_model,embedding_dim,chunk_count,status)
            VALUES (:id,:kb,:source,:doc,:build,:collection,:model,:dim,:count,'building')
            ON CONFLICT (knowledge_base_id, source_file_id) DO UPDATE SET
               status='building',last_error_code=NULL,updated_at=now()
            WHERE knowledge_base_vector_indexes.chunk_build_id=EXCLUDED.chunk_build_id
              AND knowledge_base_vector_indexes.collection_name=EXCLUDED.collection_name
              AND knowledge_base_vector_indexes.embedding_model=EXCLUDED.embedding_model
              AND knowledge_base_vector_indexes.embedding_dim=EXCLUDED.embedding_dim
              AND knowledge_base_vector_indexes.status != 'ready'
            RETURNING id
        '''), {'id': UUID(plan['index_id']), 'kb': UUID(plan['kb_id']),
               'source': UUID(plan['source_file_id']), 'doc': UUID(plan['document_id']),
               'build': UUID(plan['chunk_build_id_requested']), 'collection': plan['collection_name'],
               'model': plan['embedding_model'], 'dim': plan['embedding_dim'],
               'count': plan['chunk_count_requested']})
        # Check after upsert; a concurrent membership removal is not silently ignored.
        count = (await conn.execute(text('''
            SELECT count(*) FROM knowledge_base_vector_indexes x
            JOIN knowledge_base_documents kbd ON kbd.kb_id=x.knowledge_base_id AND kbd.document_id=x.document_id
            JOIN knowledge_bases kb ON kb.id=kbd.kb_id
            WHERE x.id=:id AND x.status='building' AND kb.status='active' AND x.chunk_build_id=:build
        '''), {'id': UUID(plan['index_id']), 'build': UUID(plan['chunk_build_id_requested'])})).scalar_one()
        if count != 1:
            raise ValueError('P5_INDEX_CLAIM_OR_MEMBERSHIP_FAILED')


async def finish_index(db, plan: dict) -> None:
    async with db.engine.begin() as conn:
        result = await conn.execute(text('''
            UPDATE knowledge_base_vector_indexes SET status='ready',indexed_at=now(),
                   updated_at=now(),last_error_code=NULL
            WHERE id=:id AND chunk_build_id=:build AND status='building'
              AND EXISTS (SELECT 1 FROM knowledge_base_documents kbd
                          JOIN knowledge_bases kb ON kb.id=kbd.kb_id
                          WHERE kbd.kb_id=knowledge_base_vector_indexes.knowledge_base_id
                            AND kbd.document_id=knowledge_base_vector_indexes.document_id
                            AND kb.status='active')
        '''), {'id': UUID(plan['index_id']), 'build': UUID(plan['chunk_build_id_requested'])})
        if result.rowcount != 1:
            raise ValueError('P5_INDEX_READY_TRANSITION_FAILED')


async def fail_index(db, plan: dict, code: str) -> None:
    # No raw exception bodies, texts, tokens, or user data in error_code.
    if not re.fullmatch(r'P5_[A-Z0-9_]{1,85}', code):
        code = 'P5_INDEX_PUBLICATION_FAILED'
    async with db.engine.begin() as conn:
        await conn.execute(text('''
            UPDATE knowledge_base_vector_indexes SET status='failed',last_error_code=:error,
                   updated_at=now() WHERE id=:id AND status='building'
        '''), {'error': code, 'id': UUID(plan['index_id'])})


def get_milvus(uri: str, token: str, *, timeout: float | None = None):
    from app.db.bootstrap_runtime import bootstrap_store
    from app.schemas.dynamic_configuration import ConfigurationError
    from app.services.infrastructure_clients import active_infrastructure

    current = active_infrastructure.get()
    if current is not None:
        return current.milvus()
    if bootstrap_store().managed:
        raise ConfigurationError("INFRASTRUCTURE_MILVUS_CONTEXT_REQUIRED")
    from pymilvus import MilvusClient
    if timeout is None:
        try:
            from app.core.config import get_settings
            timeout = float(getattr(get_settings(), 'CDP_MILVUS_TIMEOUT_SECONDS', 30.0))
        except Exception:
            timeout = 30.0
    kw: dict[str, Any] = {'uri': validate_service_uri(uri, allow_grpc=True), 'timeout': timeout}
    if token:
        kw['token'] = token
    return MilvusClient(**kw)


def ensure_collection(
    client,
    collection_name: str,
    dimension: int,
    *,
    require_existing: bool = False,
) -> None:
    """Create an explicitly dimensioned, field-typed collection when absent.

    Never drop or recreate a preexisting collection; fail closed on schema conflict.
    When require_existing=True (PostgreSQL already holds ready indexes for this
    collection), refuse to silently create an empty replacement collection.
    """
    from pymilvus import MilvusClient, DataType
    if not client.has_collection(collection_name):
        if require_existing:
            raise ValueError('P5_MILVUS_COLLECTION_NOT_FOUND')
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        for field, maxlen in [('vector_id', 64), ('kb_id', 36), ('source_file_id', 36),
                               ('document_id', 36), ('index_id', 36), ('chunk_id', 36),
                               ('content_sha256', 64)]:
            schema.add_field(field_name=field, datatype=DataType.VARCHAR, max_length=maxlen,
                             is_primary=field == 'vector_id')
        schema.add_field(field_name='chunk_index', datatype=DataType.INT64)
        schema.add_field(field_name='embedding', datatype=DataType.FLOAT_VECTOR, dim=dimension)
        index = MilvusClient.prepare_index_params()
        index.add_index(field_name='embedding', index_type='AUTOINDEX', metric_type='COSINE')
        client.create_collection(collection_name=collection_name, schema=schema,
                                 index_params=index, consistency_level='Strong')
    description = client.describe_collection(collection_name=collection_name)
    fields = {str(f.get('name')): f for f in description.get('fields', [])}
    if set(fields) != {'vector_id','kb_id','source_file_id','document_id','index_id','chunk_id',
                       'content_sha256','chunk_index','embedding'}:
        raise ValueError('P5_MILVUS_COLLECTION_SCHEMA_MISMATCH')
    try:
        dim = int(fields['embedding'].get('params', {}).get('dim'))
    except (ValueError, TypeError):
        raise ValueError('P5_MILVUS_COLLECTION_DIMENSION_UNREADABLE') from None
    if dim != dimension or not fields['vector_id'].get('is_primary'):
        raise ValueError('P5_MILVUS_COLLECTION_SCHEMA_MISMATCH')
    client.load_collection(collection_name=collection_name)


def verify_milvus_rows(client, plan: dict) -> dict:
    has_collection = getattr(client, 'has_collection', None)
    if callable(has_collection) and not has_collection(plan['collection_name']):
        raise ValueError('P5_MILVUS_COLLECTION_NOT_FOUND')
    idx = plan['index_id']
    rows = client.query(collection_name=plan['collection_name'],
                        filter=f'index_id == "{idx}"',
                        output_fields=['vector_id', 'chunk_id', 'chunk_index', 'content_sha256'],
                        limit=MAX_INDEX_CHUNKS, consistency_level='Strong')
    expected = {
        stable_vector_id(UUID(idx), r['chunk_index']): (str(r['chunk_id']), r['chunk_index'], r['content_sha256'])
        for r in plan['_chunks']
    }
    if len(rows) != len(expected):
        raise ValueError('P5_MILVUS_ROW_COUNT_MISMATCH')
    seen: set[str] = set()
    for r in rows:
        key = r.get('vector_id')
        if key in seen or key not in expected:
            raise ValueError('P5_MILVUS_VECTOR_ID_MISMATCH')
        seen.add(key)
        if (str(r.get('chunk_id')), r.get('chunk_index'), r.get('content_sha256')) != expected[key]:
            raise ValueError('P5_MILVUS_CHUNK_METADATA_MISMATCH')
    return {'verified_vectors': len(rows), 'verified_unique': len(seen)}


def publish_vectors(plan: dict, *, milvus_uri: str, milvus_token: str,
                    embedding_base_url: str, embedding_model: str, embedding_api_key: str,
                    batch_size: int = 4, timeout: float = 90.0, progress=None, timings=None,
                    milvus_timeout: float | None = None,
                    require_existing_collection: bool = False, embedding_retries: int = 2) -> dict:
    if not 1 <= batch_size <= 16:
        raise ValueError('P5_EMBEDDING_BATCH_SIZE_INVALID')
    client = (
        get_milvus(milvus_uri, milvus_token, timeout=milvus_timeout)
        if milvus_timeout is not None
        else get_milvus(milvus_uri, milvus_token)
    )
    try:
        if require_existing_collection:
            ensure_collection(client, plan['collection_name'], plan['embedding_dim'], require_existing=True)
        else:
            ensure_collection(client, plan['collection_name'], plan['embedding_dim'])
        total = len(plan['_chunks'])
        from app.services.model_calls import call_context
        from uuid import uuid4
        request_id = str(uuid4())
        for start in range(0, total, batch_size):
            segment = plan['_chunks'][start:start+batch_size]
            started = perf_counter()
            with call_context(purpose="embedding_build", resource_id=plan.get("document_id"), logical_id=request_id):
                vectors = embed_texts([without_caption_label(r['chunk_text']) for r in segment],
                                      base_url=embedding_base_url, model=embedding_model,
                                      token=embedding_api_key, dimension=plan['embedding_dim'],
                                      timeout=timeout, retries=embedding_retries)
            if timings is not None:
                timings["embedding"] = timings.get("embedding", 0) + (perf_counter() - started) * 1000
            records = []
            for r, vec in zip(segment, vectors):
                records.append({
                    'vector_id': stable_vector_id(UUID(plan['index_id']), r['chunk_index']),
                    'kb_id': plan['kb_id'], 'source_file_id': plan['source_file_id'],
                    'document_id': plan['document_id'], 'index_id': plan['index_id'],
                    'chunk_id': str(r['chunk_id']), 'chunk_index': r['chunk_index'],
                    'content_sha256': r['content_sha256'], 'embedding': vec,
                })
            started = perf_counter()
            result = client.upsert(collection_name=plan['collection_name'], data=records)
            if timings is not None:
                timings["milvus_write"] = timings.get("milvus_write", 0) + (perf_counter() - started) * 1000
            if result.get('upsert_count') != len(records):
                raise ValueError('P5_MILVUS_UPSERT_COUNT_MISMATCH')
            print(f'P5_INDEX_PROGRESS {min(start+batch_size,total)}/{total}', flush=True)
            if progress is not None:
                progress(min(start + batch_size, total))
        started = perf_counter()
        client.flush(collection_name=plan['collection_name'])
        if timings is not None:
            timings["milvus_write"] = timings.get("milvus_write", 0) + (perf_counter() - started) * 1000
        started = perf_counter()
        verification = verify_milvus_rows(client, plan)
        if timings is not None:
            timings["milvus_verify"] = (perf_counter() - started) * 1000
        return verification
    finally:
        close = getattr(client, 'close', None)
        if callable(close):
            close()


async def index_build(db, *, kb_id: UUID, build_id: UUID, model: str, dimension: int,
                      apply: bool, milvus_uri: str, milvus_token: str,
                      embedding_base_url: str, embedding_api_key: str,
                      batch_size: int = 4, timeout: float = 90.0) -> dict:
    await db.probe()
    plan = await load_plan(db, kb_id, build_id, model, dimension)
    display = {key: val for key, val in plan.items() if not key.startswith('_')}
    existing = plan['existing_index']
    if existing and existing['status'] == 'ready':
        return {**display, 'result': 'ALREADY_INDEXED', 'dry_run': not apply,
                'active_build_id': existing['chunk_build_id'], 'active_chunk_count': existing['chunk_count']}
    if not apply:
        return {**display, 'result': 'READY_TO_INDEX', 'dry_run': True,
                'required_embedding_calls': (len(plan['_chunks']) + batch_size - 1)//batch_size}
    key = lock_key(kb_id)
    async with db.engine.connect() as lock_connection:
        locked = (await lock_connection.execute(
            text('SELECT pg_try_advisory_lock(:key)'), {'key': key})).scalar_one()
        await lock_connection.commit()
        if not locked:
            raise ValueError('P5_INDEX_ALREADY_RUNNING')
        try:
            if await embedding_schema_ready(lock_connection):
                raise ValueError('P5_USE_MODEL_INDEX_API')
            if await vector_schema_ready(lock_connection):
                configured = (await lock_connection.execute(text("""
                    SELECT EXISTS (
                        SELECT 1 FROM knowledge_base_vector_indexes x
                        JOIN vector_index_model_configs c ON c.index_id=x.id
                        WHERE x.knowledge_base_id=:kb)
                """), {'kb': kb_id})).scalar_one()
                if configured:
                    raise ValueError('P5_USE_MODEL_INDEX_API')
            mixed = (await lock_connection.execute(text("""
                SELECT EXISTS (SELECT 1 FROM knowledge_base_vector_indexes
                    WHERE knowledge_base_id=:kb AND status='ready' AND collection_name != :collection)
            """), {'kb': kb_id, 'collection': plan['collection_name']})).scalar_one()
            if mixed:
                raise ValueError('P5_SEARCH_MIXED_MODELS_UNSUPPORTED')
            collection_already_ready = bool((await lock_connection.execute(text("""
                SELECT EXISTS (SELECT 1 FROM knowledge_base_vector_indexes
                    WHERE status='ready' AND collection_name = :collection)
            """), {'collection': plan['collection_name']})).scalar_one())
            await lock_connection.commit()
            # Important: re-read inside advisory lock before attempting any writes.
            plan = await load_plan(db, kb_id, build_id, model, dimension)
            existing = plan['existing_index']
            if existing and existing['status'] == 'ready':
                return {**display, 'result': 'ALREADY_INDEXED', 'dry_run': False,
                        'active_build_id': existing['chunk_build_id']}
            await mark_index_building(db, plan)
            try:
                result = await asyncio.to_thread(
                    publish_vectors, plan, milvus_uri=milvus_uri, milvus_token=milvus_token,
                    embedding_base_url=embedding_base_url, embedding_model=model,
                    embedding_api_key=embedding_api_key, batch_size=batch_size, timeout=timeout,
                    require_existing_collection=collection_already_ready)
                await finish_index(db, plan)
            except Exception as exc:
                code = str(exc) if isinstance(exc, ValueError) and str(exc).startswith('P5_') else 'P5_INDEX_PUBLICATION_FAILED'
                await fail_index(db, plan, code)
                raise
            return {**display, 'result': 'INDEXED', 'dry_run': False, **result}
        finally:
            await lock_connection.execute(text('SELECT pg_advisory_unlock(:key)'), {'key': key})
            await lock_connection.commit()

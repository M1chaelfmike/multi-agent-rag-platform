"""P5-02a infrastructure preflight: read-only DB & Milvus; optional tiny embedding request.

Does not create a collection, index, SQL schema, chunk, or processing task.
All credentials stay in memory and are never logged or included in results.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse
from uuid import UUID


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ALEMBIC_REVISION = '20261124_0003'
MAX_VERIFIABLE_CHUNKS = 10000


def validate_service_uri(uri: str, *, allow_grpc: bool = False, allow_api_path: bool = False) -> str:
    """Disallow accidental plaintext credential disclosure to remote HTTP hosts."""
    uri = uri.strip().rstrip('/')
    parsed = urlparse(uri)
    allowed = {'http', 'https'} | ({'grpc', 'grpcs'} if allow_grpc else set())
    if (parsed.scheme not in allowed or not parsed.hostname or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment or
            (parsed.path not in ('', '/') and
             not (allow_api_path and parsed.path in ('/v1', '/api/v1')))):
        raise ValueError('P5_INVALID_SERVICE_URI')
    if parsed.scheme in {'http', 'grpc'}:
        trusted = {'localhost', '127.0.0.1', '::1'}
        if 'CDP_TRUSTED_HTTP_HOSTS' in os.environ:
            raw_trusted = os.environ.get('CDP_TRUSTED_HTTP_HOSTS', '')
        elif 'CDP_P5_TRUSTED_HTTP_HOSTS' in os.environ:
            raw_trusted = os.environ.get('CDP_P5_TRUSTED_HTTP_HOSTS', '')
        else:
            from app.core.config_loader import is_yaml_mode_enabled
            if is_yaml_mode_enabled():
                from app.core.config import get_config_bundle
                trusted.update(get_config_bundle().trusted_http_hosts)
            raw_trusted = ''
        trusted.update(host.strip().lower() for host in raw_trusted.split(',') if host.strip())
        if parsed.hostname.lower() not in trusted:
            raise ValueError('P5_PLAINTEXT_NON_LOOPBACK_URI_REFUSED')
    return uri


def validate_embedding_result(payload: Any, expected_dim: int | None = None) -> dict:
    """Read dimensions only, never display/copy actual embedding numbers."""
    if not isinstance(payload, dict) or not isinstance(payload.get('data'), list) or len(payload['data']) != 1:
        raise ValueError('P5_EMBEDDING_RESPONSE_COUNT_INVALID')
    row = payload['data'][0]
    if not isinstance(row, dict):
        raise ValueError('P5_EMBEDDING_RESPONSE_INVALID')
    vector = row.get('embedding')
    if not isinstance(vector, list) or not vector:
        raise ValueError('P5_EMBEDDING_VECTOR_MISSING')
    if len(vector) > 65536:
        raise ValueError('P5_EMBEDDING_DIMENSION_UNREASONABLE')
    for v in vector:
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError('P5_EMBEDDING_VECTOR_NONFINITE')
    dim = len(vector)
    if expected_dim is not None and expected_dim != dim:
        raise ValueError('P5_EMBEDDING_EXPECTED_DIMENSION_MISMATCH')
    return {'ok': True, 'dimension': dim, 'vector_count': 1,
            'expected_dimension': expected_dim}


def probe_embedding(base_url: str, model: str, api_key: str, timeout: float,
                    expected_dim: int | None = None, transport: Any = None) -> dict:
    """POST a single, fixed benign input to /embeddings. May consume tokens."""
    import httpx

    base_url = validate_service_uri(base_url, allow_api_path=True)
    if not model or not model.strip() or len(model) > 200:
        raise ValueError('P5_EMBEDDING_MODEL_NOT_SET')
    kwargs: dict[str, Any] = {'timeout': timeout}
    if transport is not None:
        kwargs['transport'] = transport
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    with httpx.Client(**kwargs) as client:
        response = client.post(
            f'{base_url}/embeddings',
            headers=headers,
            json={'model': model, 'input': ['P5 preflight dimension check.'], 'encoding_format': 'float'},
        )
        if response.status_code != 200:
            # Do not print remote error body: it can echo headers or credentials.
            return {'ok': False, 'error': 'P5_EMBEDDING_HTTP_ERROR', 'status_code': response.status_code}
        return validate_embedding_result(response.json(), expected_dim)


def safe_endpoint_label(uri: str) -> str:
    """Log only the public origin and API path, never userinfo, token or query."""
    try:
        p = urlparse(uri)
        host = p.hostname or '<invalid-host>'
        port = f':{p.port}' if p.port else ''
        return f'{p.scheme}://{host}{port}{p.path}'.rstrip('/')
    except (ValueError, TypeError):
        return '<invalid-uri>'


@dataclass(frozen=True)
class P5CliSettings:
    """Unified connection view for P5 indexing, search, and preflight CLIs."""

    CDP_MILVUS_URI: str
    CDP_MILVUS_TOKEN: Any
    CDP_MILVUS_TIMEOUT_SECONDS: float
    CDP_EMBEDDING_BASE_URL: str
    CDP_EMBEDDING_MODEL: str
    CDP_EMBEDDING_API_KEY: Any


def load_p5_cli_settings(*, environ: Mapping[str, str] | None = None) -> P5CliSettings:
    """Resolve P5 CLI connection settings via the unified V4/Legacy loader."""
    from dotenv import dotenv_values
    from app.core.config import get_config_bundle
    from app.core.config_loader import load_config

    env = os.environ if environ is None else environ
    bundle = get_config_bundle() if environ is None else load_config(environ=env)
    from app.db.bootstrap_store import BootstrapStore

    s = bundle.settings
    if env.get("CDP_DATABASE_BOOTSTRAP") == "1" or BootstrapStore(s.DATA_DIR).managed:
        # These historical tools take raw URL/key overrides and cannot resolve
        # the KB-bound model or a pinned client. Use the managed KB endpoints.
        raise ValueError("BOOTSTRAP_USE_MANAGED_INDEX_API")
    legacy_dotenv: dict[str, str] = {}
    if bundle.mode == 'legacy' and environ is None:
        env_path = PROJECT_ROOT / '.env'
        if env_path.is_file():
            legacy_dotenv = {
                k: v for k, v in dotenv_values(env_path, encoding='utf-8').items()
                if isinstance(k, str) and v is not None
            }
    emb_base = (
        env.get('CDP_EMBEDDING_BASE_URL', '').strip()
        or legacy_dotenv.get('CDP_EMBEDDING_BASE_URL', '').strip()
        or s.LLAMA_SWAP_BASE_URL
    )
    emb_model = (
        env.get('CDP_EMBEDDING_MODEL', '').strip()
        or legacy_dotenv.get('CDP_EMBEDDING_MODEL', '').strip()
        or s.EMBEDDING_MODEL
    )
    emb_key = s.CDP_EMBEDDING_API_KEY if s.CDP_EMBEDDING_API_KEY.get_secret_value() else s.CDP_LOCAL_MODEL_API_KEY
    return P5CliSettings(
        CDP_MILVUS_URI=s.CDP_MILVUS_URI,
        CDP_MILVUS_TOKEN=s.CDP_MILVUS_TOKEN,
        CDP_MILVUS_TIMEOUT_SECONDS=float(getattr(s, 'CDP_MILVUS_TIMEOUT_SECONDS', 30.0)),
        CDP_EMBEDDING_BASE_URL=emb_base,
        CDP_EMBEDDING_MODEL=emb_model,
        CDP_EMBEDDING_API_KEY=emb_key,
    )


def probe_milvus(uri: str, token: str, *, timeout: float | None = None) -> dict:
    uri = validate_service_uri(uri, allow_grpc=True)
    try:
        from pymilvus import MilvusClient
    except ImportError:
        return {'ok': False, 'error': 'PYMILVUS_NOT_INSTALLED',
                'hint': 'python -m pip install "pymilvus>=2.5,<3"'}
    effective_timeout = 10 if timeout is None else timeout
    opts: dict[str, Any] = {'uri': uri, 'timeout': effective_timeout}
    if token:
        opts['token'] = token
    client = MilvusClient(**opts)
    try:
        names = client.list_collections()
        if not isinstance(names, (list, tuple)):
            raise ValueError('P5_UNEXPECTED_MILVUS_RESPONSE')
        return {'ok': True, 'collections_count': len(names),
                'collections_preview': [str(x) for x in names[:10]],
                'collection_created': False}
    finally:
        close = getattr(client, 'close', None)
        if callable(close):
            close()


def verify_chunk_records(records: list[dict], expected_count: int) -> dict:
    """Fail closed for gaps, altered text/hash, or impossible line/size metadata."""
    if not 1 <= expected_count <= MAX_VERIFIABLE_CHUNKS:
        raise ValueError('P5_CHUNK_COUNT_OUT_OF_BOUNDS')
    if len(records) != expected_count:
        raise ValueError('P5_CHUNK_COUNT_MISMATCH')
    oversized = tables = images = 0
    for ix, row in enumerate(records):
        if row.get('chunk_index') != ix:
            raise ValueError('P5_CHUNK_INDEX_GAP')
        content = row.get('chunk_text')
        if not isinstance(content, str) or not content.strip():
            raise ValueError('P5_CHUNK_TEXT_EMPTY')
        if (row.get('char_count') != len(content) or
                row.get('content_sha256') != sha256(content.encode('utf-8')).hexdigest()):
            raise ValueError('P5_CHUNK_TEXT_OR_SHA_MISMATCH')
        if (not isinstance(row.get('source_start_line'), int) or
                not isinstance(row.get('source_end_line'), int) or
                row['source_start_line'] < 1 or row['source_end_line'] < row['source_start_line']):
            raise ValueError('P5_CHUNK_SOURCE_LINES_INVALID')
        kinds = row.get('block_kinds')
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            raise ValueError('P5_CHUNK_KINDS_INVALID')
        oversized += int(bool(row.get('is_oversized')))
        tables += int(any(k in kinds for k in ('html_table', 'table')))
        images += int('image' in kinds)
    return {'ok': True, 'chunk_count': expected_count, 'oversized_count': oversized,
            'table_chunks': tables, 'image_chunks': images, 'content_sha256_verified': True,
            'indices_contiguous': True}


async def probe_postgres(chunk_build_id: UUID | None, expected_revision: str = EXPECTED_ALEMBIC_REVISION) -> dict:
    from sqlalchemy import text
    from app.db.session import DatabaseManager
    from app.db.settings import get_database_settings

    db = DatabaseManager(get_database_settings())
    try:
        identity = await db.probe()
        async with db.engine.connect() as conn:
            # No user data, schema, or stored configuration can be modified here.
            await conn.exec_driver_sql('SET TRANSACTION READ ONLY')
            version = (await conn.execute(text('SELECT version_num FROM alembic_version'))).scalar_one()
            if version != expected_revision:
                raise ValueError('P5_UNEXPECTED_ALEMBIC_REVISION')
            build_rows = (await conn.execute(text('''
                SELECT cb.id, cb.processing_run_id, cb.document_id,
                       cb.chunker_version, cb.chunk_count, cb.status,
                       sf.sha256 AS pdf_sha256
                FROM chunk_builds cb
                JOIN documents d ON d.id = cb.document_id
                JOIN source_files sf ON sf.id = d.source_file_id
                ORDER BY cb.created_at DESC, cb.id DESC LIMIT 10
            '''))).mappings().all()
            builds = [{k: (str(v) if isinstance(v, UUID) else v)
                       for k, v in row.items()} for row in build_rows]
            output: dict[str, Any] = {
                'ok': True, 'database': identity['database'], 'role': identity['role'],
                'alembic_revision': version, 'recent_chunk_builds': builds,
                'selected_build': None, 'linked_knowledge_bases': [],
            }
            if chunk_build_id is None:
                return output
            selected = (await conn.execute(text('''
                SELECT cb.id, cb.document_id, cb.processing_run_id,
                       cb.chunker_version, cb.chunk_count, cb.status,
                       cb.source_artifact_id, cb.markdown_sha256,
                       d.source_file_id, sf.sha256 AS pdf_sha256,
                       da.sha256 AS artifact_sha256, da.status AS artifact_status,
                       da.verified_at AS artifact_verified_at
                FROM chunk_builds cb
                JOIN documents d ON cb.document_id = d.id
                JOIN source_files sf ON sf.id = d.source_file_id
                JOIN document_artifacts da ON da.id = cb.source_artifact_id
                WHERE cb.id = CAST(:build_id AS uuid)
            '''), {'build_id': str(chunk_build_id)})).mappings().one_or_none()
            if selected is None:
                raise ValueError('P5_CHUNK_BUILD_NOT_FOUND')
            if (selected['status'] != 'completed' or selected['chunk_count'] < 1 or
                selected['artifact_status'] != 'available' or
                selected['artifact_verified_at'] is None or
                selected['artifact_sha256'] != selected['markdown_sha256']):
                raise ValueError('P5_CHUNK_BUILD_SOURCE_NOT_VERIFIED')
            rows = (await conn.execute(text('''
                SELECT chunk_index, chunk_text, content_sha256, char_count,
                       source_start_line, source_end_line, block_kinds, is_oversized
                FROM document_chunks WHERE chunk_build_id = CAST(:build_id AS uuid)
                ORDER BY chunk_index
            '''), {'build_id': str(chunk_build_id)})).mappings().all()
            verified = verify_chunk_records([dict(x) for x in rows], selected['chunk_count'])
            kb_rows = (await conn.execute(text('''
                SELECT kb.id, kb.name, kb.status
                FROM knowledge_bases kb
                JOIN knowledge_base_documents kbd ON kbd.kb_id = kb.id
                WHERE kbd.document_id = CAST(:document_id AS uuid)
                ORDER BY kb.id
            '''), {'document_id': str(selected['document_id'])})).mappings().all()
            output['selected_build'] = {
                'chunk_build_id': str(selected['id']),
                'document_id': str(selected['document_id']),
                'source_file_id': str(selected['source_file_id']),
                'pdf_sha256': selected['pdf_sha256'],
                'processing_run_id': str(selected['processing_run_id']),
                'chunker_version': selected['chunker_version'],
                **verified,
            }
            output['linked_knowledge_bases'] = [
                {'id': str(kb['id']), 'name': kb['name'], 'status': kb['status']}
                for kb in kb_rows
            ]
            output['active_kb_links'] = sum(kb['status'] == 'active' for kb in kb_rows)
            return output
    finally:
        await db.dispose()


def summarize_readiness(pg: dict, milvus: dict, embedding: dict, *, probe_requested: bool) -> dict:
    selected = pg.get('selected_build') or {}
    return {
        'P5_02A_POSTGRES_OK': pg.get('ok') is True and selected.get('ok') is True,
        'P5_02A_MILVUS_OK': milvus.get('ok') is True,
        'P5_02A_EMBEDDING_OK': probe_requested and embedding.get('ok') is True,
        'P5_02A_KB_LINK_OK': bool(pg.get('active_kb_links', 0)),
        'P5_02A_INDEX_PREREQUISITES_OK': bool(
            pg.get('ok') and selected.get('ok') and milvus.get('ok') and
            probe_requested and embedding.get('ok') and pg.get('active_kb_links', 0)
        ),
        'P5_02A_WRITE_ACTIONS_PERFORMED': False,
    }

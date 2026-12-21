"""P5-02a read-only infrastructure preflight (historical P5-02a revision 20261124_0003).

Historical note:
    Default PG revision check targets P5-02a revision 20261124_0003. Do NOT use
    this historical preflight as a V3/V4 20261130_0010 health gate; pass
    --expected-revision explicitly only when targeting a known revision.

Examples:
    python scripts/p5_preflight_embedding_milvus.py --chunk-build-id <uuid>
    python scripts/p5_preflight_embedding_milvus.py --chunk-build-id <uuid> --probe-embedding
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

from app.services.p5_index_preflight import (
    EXPECTED_ALEMBIC_REVISION, P5CliSettings, load_p5_cli_settings,
    probe_embedding, probe_milvus, probe_postgres,
    summarize_readiness, safe_endpoint_label,
)


def PreflightSettings() -> P5CliSettings:
    """Compatibility factory backed by the unified V4/Legacy configuration loader."""
    return load_p5_cli_settings()


def safe_error(exc: Exception) -> dict:
    # Only expose our own constant codes; never emit third-party exception text.
    detail = str(exc)
    value = {'ok': False, 'error_type': type(exc).__name__}
    if isinstance(exc, ValueError) and detail.startswith('P5_') and len(detail) <= 90:
        value['error_code'] = detail
    return value


def safe_call(fn, *args, **kwargs) -> dict:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return safe_error(exc)


async def safe_pg(chunk_build_id, expected_revision: str = EXPECTED_ALEMBIC_REVISION):
    try:
        return await probe_postgres(chunk_build_id, expected_revision=expected_revision)
    except Exception as exc:
        return safe_error(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description='P5-02a: read-only PG/Milvus, optional one Embedding call')
    parser.add_argument('--chunk-build-id', type=UUID, help='P5-01.1 completed ChunkBuild UUID')
    parser.add_argument('--probe-embedding', action='store_true', help='Send one test text to model (may cost tokens)')
    parser.add_argument('--embedding-base-url', help='Override local embedding OpenAI-compatible /v1 URL')
    parser.add_argument('--embedding-model', help='Override model ID, e.g. qwen3-embedding-0.6b')
    parser.add_argument('--milvus-uri', help='Override Milvus URI')
    parser.add_argument('--expect-dim', type=int, help='Optional expected vector dimension')
    parser.add_argument('--expected-revision', default=EXPECTED_ALEMBIC_REVISION,
                        help='Expected Alembic revision (historical P5-02a default: 20261124_0003)')
    parser.add_argument('--timeout', type=float, default=90.0, help='Embedding request timeout seconds (default 90)')
    args = parser.parse_args()
    if args.expect_dim is not None and not (1 <= args.expect_dim <= 65536):
        parser.error('--expect-dim must be in 1..65536')
    if not (1 <= args.timeout <= 600):
        parser.error('--timeout must be in 1..600')

    settings = PreflightSettings()
    milvus_uri = args.milvus_uri or settings.CDP_MILVUS_URI
    base_url = args.embedding_base_url or settings.CDP_EMBEDDING_BASE_URL
    model = args.embedding_model or settings.CDP_EMBEDDING_MODEL

    # No authentication secret is included in JSON, exceptions, or stdout.
    pg = asyncio.run(safe_pg(args.chunk_build_id, expected_revision=args.expected_revision))
    milvus = safe_call(
        probe_milvus,
        milvus_uri,
        settings.CDP_MILVUS_TOKEN.get_secret_value(),
        timeout=min(settings.CDP_MILVUS_TIMEOUT_SECONDS, 10.0),
    )
    if args.probe_embedding:
        embedding = safe_call(
            probe_embedding, base_url, model,
            settings.CDP_EMBEDDING_API_KEY.get_secret_value(), args.timeout,
            expected_dim=args.expect_dim,
        )
    else:
        embedding = {'ok': None, 'status': 'NOT_PROBED',
                     'note': 'Pass --probe-embedding to measure real model dimension'}
    report = {
        'stage': 'P5-02a', 'scope': 'read-only PostgreSQL + Milvus; optional one embedding request',
        'chunk_build_id_requested': str(args.chunk_build_id) if args.chunk_build_id else None,
        'embedding_model': model, 'embedding_base_url': safe_endpoint_label(base_url),
        'milvus_uri': safe_endpoint_label(milvus_uri),
        'postgresql': pg, 'milvus': milvus, 'embedding': embedding,
    }
    report.update(summarize_readiness(pg, milvus, embedding, probe_requested=args.probe_embedding))
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    # 0 means the requested connectivity checks succeeded (not that all prereqs are ready).
    success = (pg.get('ok') and milvus.get('ok') and
               (not args.probe_embedding or embedding.get('ok')))
    return 0 if success else 2


if __name__ == '__main__':
    raise SystemExit(main())

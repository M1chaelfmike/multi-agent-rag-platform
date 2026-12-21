"""Bounded read-only differences across the registered CDP storage namespaces."""
import asyncio
from datetime import datetime, timezone
from itertools import islice
import re
from uuid import UUID

from minio.error import S3Error
from sqlalchemy import bindparam, text

from app.services.legacy_artifact_storage import artifacts_bucket_for
from app.services.original_pdf_storage import make_minio_client, originals_bucket_for
from app.services.p5_vector_index import get_milvus
from app.services.p5_vector_search import build_filter

_OBJECT_REFS = """
    SELECT bucket,object_key FROM source_files WHERE bucket IS NOT NULL AND object_key IS NOT NULL
    UNION SELECT bucket,object_key FROM document_artifacts
"""
_INDEX_REFS = """
    SELECT x.collection_name, x.knowledge_base_id AS kb_id, x.chunk_count, x.status,
           coalesce(c.vector_scope_id,x.id) AS scope,
           m.document_id IS NOT NULL AS member, kb.status='active' AS active_kb,
           coalesce(c.config->>'fingerprint'=b.config->>'fingerprint',false) AS binding_matches
    FROM knowledge_base_vector_indexes x
    JOIN knowledge_bases kb ON kb.id=x.knowledge_base_id
    LEFT JOIN knowledge_base_documents m ON m.kb_id=x.knowledge_base_id AND m.document_id=x.document_id
    LEFT JOIN vector_index_model_configs c ON c.index_id=x.id
    LEFT JOIN knowledge_base_embedding_configs b ON b.kb_id=x.knowledge_base_id
"""
_CDP_COLLECTION = re.compile(r"cdp_(?:v4_s4|v5|vectors)_d[0-9]+_[a-f0-9]+")


def _minio(settings, refs, limit):
    client = make_minio_client(settings)
    issues, samples = [], {}
    for row in refs:
        bucket, key = row["bucket"], row["object_key"]
        try:
            client.stat_object(bucket, key)
        except S3Error as exc:
            if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                issues.append({"kind": "object_missing", "bucket": bucket, "key": key})
            else:
                issues.append({"kind": "object_probe_failed", "bucket": bucket, "code": exc.code})
        except Exception:
            issues.append({"kind": "object_probe_failed", "bucket": bucket})
    for bucket in sorted({settings.MINIO_BUCKET, originals_bucket_for(settings), artifacts_bucket_for(settings)}):
        try:
            samples[bucket] = [item.object_name for item in islice(
                client.list_objects(bucket, recursive=True), limit + 1)]
        except Exception:
            issues.append({"kind": "bucket_scan_failed", "bucket": bucket})
    return issues, samples


def _milvus(settings, indexes, limit):
    client = get_milvus(settings.CDP_MILVUS_URI, settings.CDP_MILVUS_TOKEN.get_secret_value())
    issues, samples = [], {}
    try:
        all_collections = set(client.list_collections(timeout=5))
        for row in indexes:
            if row["status"] != "ready":
                continue
            kb_id, scope, collection = row["kb_id"], row["scope"], row["collection_name"]
            context = {"collection": collection, "kb_id": kb_id, "scope": scope}
            if not row["member"]:
                issues.append({"kind": "ready_index_without_membership", **context})
            if collection not in all_collections:
                issues.append({"kind": "collection_missing", **context})
                continue
            try:
                counts = client.query(collection, filter=build_filter(kb_id, [scope]),
                                      output_fields=["count(*)"], consistency_level="Strong", timeout=5)
                count = counts[0]["count(*)"]
                if count != row["chunk_count"]:
                    issues.append({"kind": "vector_count_mismatch", **context,
                                   "expected": row["chunk_count"], "actual": count})
            except Exception:
                issues.append({"kind": "vector_count_probe_failed", **context})
        candidates = sorted(name for name in all_collections if _CDP_COLLECTION.fullmatch(name))
        if len(candidates) > limit:
            issues.append({"kind": "collection_sample_truncated"})
        for name in candidates[:limit]:
            try:
                samples[name] = client.query(name, filter="", output_fields=["kb_id", "index_id"],
                                             limit=limit + 1, consistency_level="Strong", timeout=5)
            except Exception:
                issues.append({"kind": "collection_scan_failed", "collection": name})
        return issues, samples
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


async def storage_audit(db, settings, limit: int) -> dict:
    async with db.engine.connect() as conn:
        refs = (await conn.execute(text(
            "SELECT * FROM (" + _OBJECT_REFS + ") r ORDER BY bucket,object_key LIMIT :limit"
        ), {"limit": limit + 1})).mappings().all()
        indexes = (await conn.execute(text(_INDEX_REFS + """
            ORDER BY (x.status='ready') DESC, x.updated_at DESC,x.id LIMIT :limit
        """), {"limit": limit + 1})).mappings().all()
    minio, milvus = await asyncio.gather(asyncio.to_thread(_minio, settings, refs[:limit], limit),
                                         asyncio.to_thread(_milvus, settings, indexes[:limit], limit),
                                         return_exceptions=True)
    issues = []
    truncated = len(refs) > limit or len(indexes) > limit
    async with db.engine.connect() as conn:
        if isinstance(minio, BaseException):
            issues.append({"kind": "minio_unavailable"})
        else:
            errors, samples = minio
            issues.extend(errors)
            lookup = text("SELECT object_key FROM (" + _OBJECT_REFS + """) r
                           WHERE bucket=:bucket AND object_key IN :keys""").bindparams(bindparam("keys", expanding=True))
            for bucket, keys in samples.items():
                truncated |= len(keys) > limit
                if not keys:
                    continue
                known = set((await conn.execute(lookup, {"bucket": bucket, "keys": keys[:limit]})).scalars())
                issues.extend({"kind": "object_without_reference_in_sample", "bucket": bucket, "key": key}
                              for key in keys[:limit] if key not in known)

        if isinstance(milvus, BaseException):
            issues.append({"kind": "milvus_unavailable"})
        else:
            errors, samples = milvus
            issues.extend(errors)
            for collection, rows in samples.items():
                truncated |= len(rows) > limit
                try:
                    pairs = {(UUID(str(row["kb_id"])), UUID(str(row["index_id"]))) for row in rows[:limit]}
                except (KeyError, ValueError, TypeError):
                    issues.append({"kind": "unexpected_vector_identity", "collection": collection})
                    continue
                if not pairs:
                    continue
                scopes = list({scope for _, scope in pairs})
                query = text("SELECT * FROM (" + _INDEX_REFS + """) x
                                WHERE collection_name=:collection AND scope IN :scopes""").bindparams(
                                    bindparam("scopes", expanding=True))
                matches = (await conn.execute(query, {"collection": collection, "scopes": scopes})).mappings()
                live = {(row["kb_id"], row["scope"]) for row in matches if
                        row["member"] and row["active_kb"] and row["binding_matches"] and row["status"] == "ready"}
                jobs = (await conn.execute(text("""
                    SELECT id,kb_id,status FROM vector_index_jobs WHERE id IN :scopes
                """).bindparams(bindparam("scopes", expanding=True)), {"scopes": scopes})).mappings()
                phases = {(job["kb_id"], job["id"]): job["status"] for job in jobs}
                for kb_id, scope in sorted(pairs - live):
                    phase = phases.get((kb_id, scope))
                    if phase in {"queued", "running"}:
                        continue
                    issues.append({"kind": "failed_index_vectors" if phase == "failed" else "vectors_without_active_index_in_sample",
                                   "collection": collection, "kb_id": kb_id, "scope": scope})
    return {"dry_run": True, "sample_limit": limit, "sample_truncated": truncated,
            "generated_at": datetime.now(timezone.utc), "issues": issues}

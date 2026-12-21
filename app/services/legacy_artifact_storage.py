"""P2-02: conservative legacy processing-artifact publication.

No change to the existing seven-stage pipeline or Docker services. This code
scans only *completed* historical pipeline instances. It copies all regular
files from data/mineru/<batch>/<instance>/ and data/outputs/<batch>/<instance>/
into a dedicated MinIO bucket, verifies bytes remotely, verifies previously
uploaded referenced images in the legacy bucket, then registers rows in
PostgreSQL. The generated artifact_manifest is uploaded *last*.

Historical runs deliberately have an unpinned fingerprint and are NEVER
eligible for automatic processing-result reuse.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import mimetypes
from pathlib import Path
import re
from typing import Any
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import (
    BatchDocument, Document, DocumentArtifact, ProcessingRun, SourceFile,
)
from app.services.legacy_batch_service import scan_legacy_batches
from app.services.original_pdf_storage import (
    is_missing_object, upload_or_verify_original, validate_bucket_name, verify_remote,
)

DEFAULT_ARTIFACT_BUCKET = 'cdp-artifacts'


def artifacts_bucket_for(settings=None) -> str:
    bucket = getattr(settings, 'MINIO_ARTIFACTS_BUCKET', None) if settings is not None else None
    return validate_bucket_name((bucket or DEFAULT_ARTIFACT_BUCKET).strip())
HEX32 = re.compile(r'^[0-9a-f]{32}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
MAX_FILES_PER_RUN = 5000
MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024
CORE_MINERU = ('result.zip', 'result_manifest.json', 'minio_manifest.json', 'caption_manifest.json')
CORE_OUTPUT = ('final.md', 'pipeline_state.json', 'quality_report.json')


@dataclass(frozen=True)
class ArtifactSpec:
    kind: str
    relative_path: str
    path: Path | None
    sha256: str
    size_bytes: int
    bucket: str
    key: str
    content_type: str


@dataclass(frozen=True)
class CompletedInstance:
    batch_id: UUID
    legacy_document_id: UUID
    position: int
    original_sha256: str
    run_id: UUID
    processor_version: str
    quality_status: str | None
    files: tuple[ArtifactSpec, ...]
    legacy_images: tuple[ArtifactSpec, ...]


@dataclass(frozen=True)
class LegacyArtifactInventory:
    instances: tuple[CompletedInstance, ...]
    skipped: int
    errors: tuple[str, ...]
    batches: int


def file_hash(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open('rb') as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
            total += len(chunk)
            if total > MAX_FILE_BYTES:
                raise ValueError('Artifact exceeds permitted migration size')
    return digest.hexdigest(), total


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(f'JSON object required: {path.name}')
    return value


def _file_type(group: str, relative: str) -> str:
    name = Path(relative).name.lower()
    names = {
        'result.zip': 'result_zip', 'result_manifest.json': 'result_manifest',
        'minio_manifest.json': 'minio_manifest', 'caption_manifest.json': 'caption_manifest',
        'text_recovery_manifest.json': 'text_recovery_manifest',
        'quality_report.json': 'quality_report', 'pipeline_state.json': 'pipeline_state',
        'final.md': 'final_markdown',
    }
    if name in names:
        return names[name]
    if name.endswith('_content_list_v2.json'):
        return 'content_list_v2'
    if name.endswith('_content_list.json'):
        return 'content_list'
    if name.endswith('_middle.json'):
        return 'middle_json'
    if name.endswith(('.png', '.jpg', '.jpeg', '.webp', '.gif')):
        return 'extracted_image'
    if name.endswith('.md'):
        return 'extracted_markdown'
    if name.endswith('.json'):
        return 'extracted_json'
    if name.endswith('.zip'):
        return 'intermediate_zip'
    return 'other_artifact'


def _files_in_directory(base: Path):
    if not base.is_dir() or base.is_symlink():
        raise ValueError('Expected non-symlink artifact directory')
    resolved = base.resolve()
    for path in sorted(base.rglob('*')):
        if path.is_symlink() or not path.resolve().is_relative_to(resolved):
            raise ValueError('Symlink or escaped artifact path')
        if path.is_file():
            yield path, path.relative_to(base).as_posix()


def stable_run_id(batch_id: UUID, document_id: UUID) -> UUID:
    return uuid5(NAMESPACE_URL, f'cdp:legacy-processing:v1:{batch_id.hex}:{document_id.hex}')


def artifact_key(document_id: UUID, run_id: UUID, group: str, relative: str) -> str:
    if group not in ('mineru', 'outputs'):
        raise ValueError('Unknown artifact group')
    rel = Path(relative)
    if not relative or rel.is_absolute() or '..' in rel.parts or '\\' in relative:
        raise ValueError('Unsafe artifact relative path')
    path_digest = hashlib.sha256((group + '/' + relative).encode('utf-8')).hexdigest()
    suffix = rel.suffix.lower()
    return f'legacy-instances/{document_id}/runs/{run_id}/files/{group}/{path_digest}{suffix}'


def manifest_key(document_id: UUID, run_id: UUID) -> str:
    return f'legacy-instances/{document_id}/runs/{run_id}/artifact_manifest.json'


def _content_type(relative: str) -> str:
    return mimetypes.guess_type(relative)[0] or 'application/octet-stream'


def scan_completed_artifacts(root: Path, *, bucket: str = DEFAULT_ARTIFACT_BUCKET,
                             data_dir: Path | None = None, allow_deferred_captions: bool = False) -> LegacyArtifactInventory:
    """Only local reads, never connects to PostgreSQL, MinIO or external APIs."""
    validate_bucket_name(bucket)
    data_dir = (data_dir if data_dir is not None else root / 'data').resolve()
    tasks = scan_legacy_batches(root, data_dir=data_dir)
    errors: list[str] = []
    instances: list[CompletedInstance] = []
    skipped = 0
    for scan in tasks:
        if scan.batch is None:
            errors.append(f'{scan.path.stem}: invalid task metadata: {scan.warnings}')
            continue
        batch = scan.batch
        for upload in batch.uploads:
            batch_hex, doc_hex = batch.batch_id.hex, upload.document_id.hex
            output_dir = data_dir / 'outputs' / batch_hex / doc_hex
            mineru_dir = data_dir / 'mineru' / batch_hex / doc_hex
            state_path = output_dir / 'pipeline_state.json'
            try:
                if not state_path.is_file():
                    skipped += 1
                    continue
                state = _json(state_path)
                if state.get('status') != 'completed':
                    skipped += 1
                    continue
                if output_dir.is_symlink() or mineru_dir.is_symlink():
                    raise ValueError('Symlink artifact root')
                for core in CORE_MINERU:
                    if not (mineru_dir / core).is_file():
                        raise ValueError(f'Missing critical artifact mineru/{core}')
                for core in CORE_OUTPUT:
                    if not (output_dir / core).is_file():
                        raise ValueError(f'Missing critical artifact outputs/{core}')
                result_manifest = _json(mineru_dir / 'result_manifest.json')
                image_manifest = _json(mineru_dir / 'minio_manifest.json')
                captions = _json(mineru_dir / 'caption_manifest.json')
                quality = _json(output_dir / 'quality_report.json')
                for name, payload in [('result', result_manifest), ('minio', image_manifest), ('caption', captions)]:
                    if payload.get('batch_id') != batch_hex or payload.get('document_id') != doc_hex:
                        raise ValueError(f'{name} manifest identity mismatch')
                deferred = allow_deferred_captions and captions.get('status') == 'deferred'
                if not deferred and captions.get('status') != 'completed':
                    raise ValueError('Caption manifest not completed')
                image_refs = result_manifest.get('markdown_image_references')
                caption_images = captions.get('images')
                minio_images = image_manifest.get('images')
                if not isinstance(image_refs, list) or not isinstance(caption_images, list) or not isinstance(minio_images, list):
                    raise ValueError('Invalid image reference lists')
                def _get_str(item, field):
                    if not isinstance(item, dict) or not isinstance(item.get(field), str):
                        raise ValueError(f'Invalid image {field} field')
                    return item[field]
                refs = set(image_refs)
                if len(refs) != len(image_refs):
                    raise ValueError('Repeated image references require explicit handling')
                if deferred and (caption_images or captions.get('deferred_image_references') != image_refs):
                    raise ValueError('Invalid deferred caption references')
                if not deferred and refs != {_get_str(x, 'image_ref') for x in caption_images}:
                    raise ValueError('Caption references differ from Markdown references')
                minio_sources = [_get_str(x, 'source').replace('\\', '/') for x in minio_images]
                if not all(any(source == ref or source.endswith('/' + ref) for source in minio_sources) for ref in refs):
                    raise ValueError('MinIO image mappings differ from Markdown references')
                if image_manifest.get('image_count') != len(minio_images):
                    raise ValueError('MinIO manifest image_count mismatch')
                legacy_bucket = image_manifest.get('bucket')
                if not isinstance(legacy_bucket, str):
                    raise ValueError('Legacy MinIO bucket is missing')
                validate_bucket_name(legacy_bucket)
                run = stable_run_id(batch.batch_id, upload.document_id)
                specs: list[ArtifactSpec] = []
                for group, directory in [('mineru', mineru_dir), ('outputs', output_dir)]:
                    for path, relative in _files_in_directory(directory):
                        sha, size = file_hash(path)
                        specs.append(ArtifactSpec(_file_type(group, relative), f'{group}/{relative}', path,
                                                  sha, size, bucket, artifact_key(upload.document_id, run, group, relative),
                                                  _content_type(relative)))
                if len(specs) > MAX_FILES_PER_RUN:
                    raise ValueError('Too many artifact files in one run')
                for required in ('result_zip','result_manifest','minio_manifest','caption_manifest',
                                 'content_list_v2','middle_json','final_markdown','quality_report'):
                    if not any(spec.kind == required for spec in specs):
                        raise ValueError(f'Missing required artifact type: {required}')
                legacy_specs: list[ArtifactSpec] = []
                for item in minio_images:
                    key = _get_str(item, 'object_key')
                    source = _get_str(item, 'source')
                    sha = _get_str(item, 'sha256')
                    size = item.get('size_bytes')
                    if not HEX64.fullmatch(sha) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
                        raise ValueError('Invalid legacy image hash/size')
                    expected_prefix = f'documents/{batch_hex}/{doc_hex}/images/'
                    if not key.startswith(expected_prefix) or '\\' in key or '/' in key[len(expected_prefix):]:
                        raise ValueError('Unsafe legacy image object key')
                    legacy_specs.append(ArtifactSpec('legacy_referenced_image', f'legacy_minio/{source}', None,
                                                     sha, size, legacy_bucket, key, _content_type(source)))
                if len({x.key for x in legacy_specs}) != len(legacy_specs):
                    raise ValueError('Duplicate legacy remote image key')
                quality_status = quality.get('quality_status', state.get('quality_status'))
                if quality_status not in ('passed','needs_review','failed',None):
                    quality_status = None
                version = str(result_manifest.get('processor_version') or 'unknown')
                instances.append(CompletedInstance(batch.batch_id, upload.document_id, upload.position,
                                                    upload.sha256, run, version, quality_status,
                                                    tuple(specs), tuple(legacy_specs)))
            except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
                errors.append(f'{batch_hex[:12]}/{doc_hex[:12]}: {type(exc).__name__}: {str(exc)[:160]}')
    return LegacyArtifactInventory(tuple(instances), skipped, tuple(errors), len(tasks))


def _manifest_payload(instance: CompletedInstance, document_id: UUID) -> bytes:
    """Deterministic content manifest; includes verified existing images, excludes itself."""
    all_specs = sorted(instance.files + instance.legacy_images, key=lambda x: (x.bucket, x.key))
    payload = {
        'schema_version': 'p2_artifacts_v1',
        'legacy_batch_id': instance.batch_id.hex,
        'legacy_document_id': instance.legacy_document_id.hex,
        'canonical_document_id': str(document_id),
        'processing_run_id': str(instance.run_id),
        'reuse_eligible': False,
        'artifacts': [
            {'artifact_type': s.kind, 'relative_path': s.relative_path,
             'bucket': s.bucket, 'object_key': s.key, 'sha256': s.sha256,
             'size_bytes': s.size_bytes, 'content_type': s.content_type}
            for s in all_specs
        ],
    }
    return (json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False) + '\n').encode('utf-8')


def manifest_artifact(instance: CompletedInstance, document_id: UUID, bucket: str) -> tuple[ArtifactSpec, bytes]:
    raw = _manifest_payload(instance, document_id)
    spec = ArtifactSpec('artifact_manifest', 'generated/artifact_manifest.json', None,
                        hashlib.sha256(raw).hexdigest(), len(raw), bucket,
                        manifest_key(document_id, instance.run_id), 'application/json')
    return spec, raw


def upload_or_verify_file(client, spec: ArtifactSpec) -> str:
    """Never overwrite an existing key, fail on unknown S3/network errors."""
    if spec.path is None:
        raise ValueError('Missing local artifact')
    sha, size = file_hash(spec.path)
    if (sha, size) != (spec.sha256, spec.size_bytes):
        raise ValueError('LOCAL_ARTIFACT_CHANGED')
    try:
        client.stat_object(spec.bucket, spec.key)
    except Exception as exc:
        if not is_missing_object(exc):
            raise
    else:
        verify_remote(client, bucket=spec.bucket, key=spec.key, sha256=sha, size_bytes=size)
        return 'VERIFIED_EXISTING'
    with spec.path.open('rb') as fh:
        client.put_object(spec.bucket, spec.key, fh, size, content_type=spec.content_type,
                          metadata={'sha256': sha})
    verify_remote(client, bucket=spec.bucket, key=spec.key, sha256=sha, size_bytes=size)
    return 'UPLOADED_VERIFIED'


def upload_or_verify_bytes(client, spec: ArtifactSpec, content: bytes) -> str:
    if (hashlib.sha256(content).hexdigest(), len(content)) != (spec.sha256, spec.size_bytes):
        raise ValueError('Generated manifest digest mismatch')
    try:
        client.stat_object(spec.bucket, spec.key)
    except Exception as exc:
        if not is_missing_object(exc):
            raise
    else:
        verify_remote(client, bucket=spec.bucket, key=spec.key,
                      sha256=spec.sha256, size_bytes=spec.size_bytes)
        return 'VERIFIED_EXISTING'
    client.put_object(spec.bucket, spec.key, io.BytesIO(content), len(content),
                      content_type=spec.content_type, metadata={'sha256': spec.sha256})
    verify_remote(client, bucket=spec.bucket, key=spec.key,
                  sha256=spec.sha256, size_bytes=spec.size_bytes)
    return 'UPLOADED_VERIFIED'


async def resolve_canonical_document(session: AsyncSession, instance: CompletedInstance) -> UUID:
    """Match imported batch position to canonical Document and exact SHA256."""
    row = (await session.execute(
        select(BatchDocument, Document, SourceFile)
        .join(Document, BatchDocument.document_id == Document.id)
        .join(SourceFile, Document.source_file_id == SourceFile.id)
        .where(BatchDocument.batch_id == instance.batch_id, BatchDocument.position == instance.position)
    )).one_or_none()
    if row is None or row[2].sha256 != instance.original_sha256:
        raise ValueError('BATCH_DOCUMENT_ORIGINAL_MISMATCH')
    if row[2].storage_status != 'available':
        raise ValueError('ORIGINAL_NOT_PUBLISHED')
    return row[1].id


async def register_verified_artifacts(session: AsyncSession, *, instance: CompletedInstance,
                                      document_id: UUID, all_specs: tuple[ArtifactSpec, ...]) -> int:
    """Caller commits once, after all remote checks; no remote I/O inside.

    Stable legacy run IDs and unique bucket/key rows make retries idempotent.
    No historical run can become reuse_eligible through this function.
    """
    sentinel = f'legacy-unpinned-v1:{instance.legacy_document_id.hex}'
    pipeline_version = 'legacy-processor-' + instance.processor_version[:40]
    await session.execute(pg_insert(ProcessingRun).values(
        id=instance.run_id, document_id=document_id,
        processing_fingerprint=sentinel, pipeline_version=pipeline_version,
        status='completed', quality_status=instance.quality_status,
        reuse_eligible=False,
    ).on_conflict_do_nothing(index_elements=['id']))
    row = await session.get(ProcessingRun, instance.run_id)
    if (row is None or row.document_id != document_id or row.processing_fingerprint != sentinel
            or row.status != 'completed' or row.reuse_eligible):
        raise ValueError('HISTORICAL_RUN_CONFLICT')
    added = 0
    now = datetime.now(timezone.utc)
    for spec in all_specs:
        insert_result = await session.execute(pg_insert(DocumentArtifact).values(
            id=uuid4(), document_id=document_id, processing_run_id=instance.run_id,
            artifact_type=spec.kind, bucket=spec.bucket, object_key=spec.key,
            sha256=spec.sha256, size_bytes=spec.size_bytes,
            content_type=spec.content_type, schema_version='p2_artifacts_v1',
            status='available', verified_at=now,
        ).on_conflict_do_nothing(index_elements=['bucket', 'object_key']))
        added += insert_result.rowcount
        existing = (await session.execute(select(DocumentArtifact).where(
            DocumentArtifact.bucket == spec.bucket, DocumentArtifact.object_key == spec.key,
        ))).scalar_one()
        if (existing.document_id != document_id or existing.processing_run_id != instance.run_id
                or existing.artifact_type != spec.kind or existing.sha256 != spec.sha256
                or existing.size_bytes != spec.size_bytes or existing.status != 'available'):
            raise ValueError('ARTIFACT_REGISTRATION_CONFLICT')
    return added

"""S7.8 document management and exact multi-implementation retrieval APIs."""

from __future__ import annotations

import os
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.api.authentication import NO_STORE
from app.api.private_assets import Private, respond
from app.db.session import get_database_manager
from app.schemas.document_management import (
    BulkUpdateItem, BulkUpdateResponse, ChunkPage, DeleteAccepted, DeleteStatus,
    ConfidentialityUpdate, DocumentReplacementAccepted, DocumentUploadAccepted,
    DocumentLinkAccepted, DocumentUploadOptions, MultiRetrievalRequest,
    MultiRetrievalResponse, ProcessingHistoryEvent, RegenerateCaptionsRequest,
    RetrievalEnabledUpdate,
    UploadedSourceView, WorkspaceDocumentCandidatePage, WorkspaceDocumentDetail,
    WorkspaceDocumentPage,
)
from app.schemas.document_ai import DocumentAIBatch, DocumentAIBatchResult, DocumentAIEdit, DocumentAIInfo
from app.services import document_ai
from app.services.document_access import (
    DocumentAccessService, DocumentContextRequired, DocumentWriteDenied,
    GlobalDocumentAccessDenied,
)
from app.services.document_deletion import DocumentDeletionService
from app.services.document_management import DocumentConflict, DocumentNotFound, DocumentService
from app.services.document_stages import (
    DocumentStage, StageLocked, get_max_open_stage, require_open_stage,
)
from app.services.document_storage import (
    DocumentBlobStore, DocumentStorageUnavailable, InvalidDocumentUpload,
)
from app.services.document_upload import (
    OriginalStorageUnavailable, UploadConflict, UploadOnlyDocumentService,
    UploadPermissionDenied,
)
from app.services.index_versions import IndexVersionService
from app.services.multi_implementation_retrieval import RetrievalUnavailable


router = APIRouter(prefix="/v5", tags=["S7.8 document management"])
MAX_UPLOAD = int(os.getenv("CDP_DOCUMENT_MAX_BYTES", str(64 * 1024 * 1024)))


def blobs(api) -> DocumentBlobStore:
    # Sealed artifacts remain in the existing LocalOriginals repository.
    # Preview document sources use MinIO when the deployment configures it.
    return DocumentBlobStore.from_settings(
        api.store.root,
        min(MAX_UPLOAD, 256 * 1024 * 1024),
    )


def documents(api, embeddings=None) -> DocumentService:
    return DocumentService(api, blobs(api), embeddings=embeddings)


def upload_documents_service(api) -> UploadOnlyDocumentService:
    return UploadOnlyDocumentService(api, blobs(api))


def factory():
    return get_database_manager().session_factory


def not_found(exc: Exception):
    raise HTTPException(404, "NOT_FOUND", headers=NO_STORE) from None


async def _resolved(value):
    return value


async def document_value(operation):
    try:
        return await operation
    except (DocumentNotFound, LookupError):
        raise HTTPException(404, "NOT_FOUND", headers=NO_STORE) from None
    except DocumentContextRequired:
        raise HTTPException(400, "KB_CONTEXT_REQUIRED", headers=NO_STORE) from None
    except (GlobalDocumentAccessDenied, DocumentWriteDenied, UploadPermissionDenied):
        raise HTTPException(403, "FORBIDDEN", headers=NO_STORE) from None
    except (StageLocked, UploadConflict) as exc:
        raise HTTPException(409, str(exc), headers=NO_STORE) from None
    except OriginalStorageUnavailable as exc:
        raise HTTPException(503, str(exc), headers=NO_STORE) from None
    except InvalidDocumentUpload as exc:
        raise HTTPException(400, str(exc), headers=NO_STORE) from None
    except DocumentConflict as exc:
        raise HTTPException(409, str(exc), headers=NO_STORE) from None
    except DocumentStorageUnavailable as exc:
        raise HTTPException(503, str(exc), headers=NO_STORE) from None


async def document_response(api, operation, *, denial: str, status: int = 200):
    value = await document_value(operation)
    if value is None:
        return Response(status_code=204, headers=NO_STORE)
    return await respond(api, _resolved(value), denial=denial, status=status)


async def read_document_upload(file: UploadFile) -> bytes:
    content = await file.read(MAX_UPLOAD + 1)
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "DOCUMENT_TOO_LARGE", headers=NO_STORE)
    return content


@router.get("/documents/configurations")
async def configurations(api: Private, historical: bool = False):
    return await document_response(
        api, documents(api).configurations(historical=historical), denial="documents.configurations",
    )


@router.get("/documents/upload-options", response_model=DocumentUploadOptions)
async def upload_options(api: Private):
    async with api.transaction():
        return await DocumentAccessService(api).upload_options()


@router.post("/documents/ai-info/batch", response_model=DocumentAIBatchResult)
async def document_ai_batch(body: DocumentAIBatch, api: Private):
    return await document_response(api, document_ai.batch(api, body), denial="document.ai.batch")


@router.patch("/documents/{document_id}/ai-info", response_model=DocumentAIInfo)
async def edit_document_ai(document_id: UUID, body: DocumentAIEdit, api: Private, kb_id: UUID | None = None):
    return await document_response(api, document_ai.edit(api, document_id, kb_id, body),
                                   denial="document.ai.edit")


@router.get("/documents", response_model=WorkspaceDocumentPage)
async def list_documents(
    api: Private,
    limit: Annotated[int, Query(ge=1, le=100)] = 100,
    offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    q: Annotated[str | None, Query(max_length=255)] = None,
    linkage: Annotated[str | None, Query(pattern="^(unlinked)$")] = None,
    confidential: bool | None = None,
):
    async def operation():
        async with api.transaction():
            return await DocumentAccessService(api).list_global_documents(
                limit=limit, offset=offset, query=q, linkage=linkage,
                confidential=confidential,
            )
    return await document_response(api, operation(), denial="documents.list")


@router.get("/kb/{kb_id}/documents", response_model=WorkspaceDocumentPage)
async def list_kb_documents(
    kb_id: UUID,
    api: Private,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    q: Annotated[str | None, Query(max_length=255)] = None,
    extension: Annotated[str | None, Query(pattern="^(pdf|md)$")] = None,
    confidential: bool | None = None,
):
    async def operation():
        async with api.transaction():
            return await DocumentAccessService(api).list_kb_documents(
                kb_id, limit=limit, offset=offset, query=q, extension=extension,
                confidential=confidential,
            )
    return await document_response(api, operation(), denial="documents.kb.list")


@router.get(
    "/kb/{kb_id}/document-candidates",
    response_model=WorkspaceDocumentCandidatePage,
)
async def list_document_candidates(
    kb_id: UUID,
    api: Private,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    q: Annotated[str | None, Query(max_length=255)] = None,
    extension: Annotated[str | None, Query(pattern="^(pdf|md)$")] = None,
):
    async def operation():
        async with api.transaction():
            return await DocumentAccessService(api).list_document_candidates(
                kb_id, limit=limit, offset=offset, query=q, extension=extension,
            )
    return await document_response(
        api, operation(), denial="documents.kb.candidates",
    )


@router.post("/documents", response_model=DocumentUploadAccepted, status_code=201)
async def upload_document(
    api: Private,
    file: Annotated[UploadFile, File()],
    kb_ids: Annotated[list[UUID], Form()],
    confidential: Annotated[bool, Form()],
    target_stage: Annotated[DocumentStage | None, Form()] = None,
    analyze_images: Annotated[bool | None, Form()] = None,
):
    async def operation():
        content = await read_document_upload(file)
        return await upload_documents_service(api).upload(
            file.filename or "", content, kb_ids=kb_ids,
            confidential=confidential, target_stage=target_stage, analyze_images=analyze_images,
        )
    return await document_response(api, operation(), denial="documents.upload", status=201)


@router.get("/documents/{document_id}", response_model=WorkspaceDocumentDetail)
async def document_detail(
    document_id: UUID, api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    async def operation():
        async with api.transaction():
            return await DocumentAccessService(api).workspace(document_id, kb_id)
    return await document_response(api, operation(), denial="documents.detail")


@router.post(
    "/documents/{document_id}/replace",
    response_model=DocumentReplacementAccepted,
    status_code=201,
)
async def replace_document(
    document_id: UUID, api: Private, file: Annotated[UploadFile, File()],
    target_stage: Annotated[DocumentStage | None, Form()] = None,
    analyze_images: Annotated[bool | None, Form()] = None,
    kb_id: Annotated[UUID | None, Form()] = None,
):
    async def operation():
        content = await read_document_upload(file)
        return await upload_documents_service(api).replace(
            document_id, file.filename or "", content,
            kb_id=kb_id, target_stage=target_stage, analyze_images=analyze_images,
        )
    return await document_response(api, operation(), denial="documents.replace", status=201)


@router.post("/documents/{document_id}/kb/{kb_id}", response_model=DocumentLinkAccepted)
async def link_document_to_kb(document_id: UUID, kb_id: UUID, api: Private):
    async def operation():
        return await upload_documents_service(api).link_kb(document_id, kb_id)
    return await document_response(api, operation(), denial="documents.kb.link")


@router.delete("/documents/{document_id}/kb/{kb_id}", status_code=204)
async def unlink_document_from_kb(document_id: UUID, kb_id: UUID, api: Private):
    async def operation():
        await upload_documents_service(api).unlink_kb(
            document_id, kb_id, context_kb_id=kb_id,
        )
        return None
    return await document_response(api, operation(), denial="documents.kb.unlink", status=204)


@router.patch(
    "/documents/{document_id}/confidentiality",
    response_model=WorkspaceDocumentDetail,
)
async def update_document_confidentiality(
    document_id: UUID, request: ConfidentialityUpdate, api: Private,
):
    async def operation():
        return await upload_documents_service(api).update_confidentiality(
            document_id, request.kb_id,
            confidential=request.confidential, confirm=request.confirm,
        )
    return await document_response(
        api, operation(), denial="documents.confidentiality.update",
    )


@router.patch(
    "/documents/{document_id}/retrieval",
    response_model=WorkspaceDocumentDetail,
)
async def update_document_retrieval(
    document_id: UUID,
    request: RetrievalEnabledUpdate,
    api: Private,
):
    async def operation():
        return await upload_documents_service(api).set_retrieval_enabled(
            document_id,
            request.kb_id,
            retrieval_enabled=request.retrieval_enabled,
        )
    return await document_response(
        api, operation(), denial="documents.retrieval.update",
    )


@router.get(
    "/documents/{document_id}/source-versions",
    response_model=list[UploadedSourceView],
)
async def source_versions(
    document_id: UUID, api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    return await document_response(
        api,
        upload_documents_service(api).source_versions(document_id, kb_id),
        denial="documents.source.list",
    )


@router.get("/documents/{document_id}/source-versions/{source_version_id}/content")
async def source_content(
    document_id: UUID, source_version_id: UUID, api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    metadata, content = await document_value(
        upload_documents_service(api).source_content(
            document_id, source_version_id, kb_id,
        ),
    )
    filename = "".join(
        ch for ch in metadata["filename"] if ch.isprintable() and ch not in '"/\\'
    )
    # Starlette encodes headers as Latin-1. Keep the filename fallback ASCII.
    if filename.isascii() and "%" not in filename:
        disposition = f'inline; filename="{filename}"'
    else:
        fallback = "original.pdf" if metadata["mime_type"] == "application/pdf" else "original.md"
        disposition = f'inline; filename="{fallback}"; filename*=UTF-8\'\'{quote(filename, safe="")}'
    return Response(
        content=content, media_type=metadata["mime_type"],
        headers={
            **NO_STORE,
            "Content-Disposition": disposition,
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/documents/{document_id}/regenerate-captions", status_code=202)
async def regenerate_captions(
    document_id: UUID,
    body: RegenerateCaptionsRequest,
    api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    from app.services.task_center import TaskCenterService

    async def op():
        require_open_stage(DocumentStage(body.target_stage))
        async with api.transaction():
            doc, *_ = await DocumentAccessService(api).resolve_document_context(document_id, kb_id)
            sv_id = doc["current_source_version_id"]
            if sv_id is None:
                raise DocumentConflict("DOCUMENT_SOURCE_MISSING")
            svc = TaskCenterService(api)
            return await svc.start_run(
                document_id=document_id,
                source_version_id=sv_id,
                target_stage=DocumentStage(body.target_stage),
                start_stage=DocumentStage.VLM_CAPTION, analyze_images=True,
                run_kind="reprocess",
                force_rebuild=True,
                caption_options=body,
                extra_details={"vlm_model_id": str(body.vlm_model_id)} if body.vlm_model_id else None,
            )
    return await document_response(api, op(), denial="documents.captions.regenerate", status=202)


@router.get("/documents/{document_id}/markdown-versions", response_model=list[dict])
async def markdown_versions(
    document_id: UUID, api: Private,
    source_version_id: UUID | None = None,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    from sqlalchemy import text as sql_text

    async def operation():
        async with api.transaction():
            await DocumentAccessService(api).resolve_document_context(document_id, kb_id)
            require_open_stage(DocumentStage.MARKDOWN)
            params: dict = {"document": document_id}
            extra = ""
            if source_version_id is not None:
                extra = " AND mv.source_version_id=:source"
                params["source"] = source_version_id
            rows = (await api.db.execute(sql_text(f"""
                SELECT mv.markdown_id, mv.source_version_id, sv.revision AS source_revision,
                       mv.markdown_kind AS kind, mv.created_at,
                       a.snapshot->'compute'->'options'->'structure' AS structure,
                       (a.snapshot->'compute'->'options'->>'caption_identity' IS NOT NULL) AS enhanced
                  FROM v5_document_markdown_versions mv
                  JOIN v5_artifacts a ON a.artifact_id=mv.markdown_id AND a.state='verified'
                  JOIN v5_document_source_versions sv
                    ON sv.document_id=mv.document_id
                   AND sv.source_version_id=mv.source_version_id
                 WHERE mv.document_id=:document{extra}
                 ORDER BY sv.revision DESC, mv.created_at DESC
            """), params)).mappings().all()
            return [dict(row) for row in rows]
    return await document_response(api, operation(), denial="documents.markdown.list")


@router.get("/documents/{document_id}/markdown-versions/{markdown_id}/content")
async def markdown_content(
    document_id: UUID, markdown_id: UUID, api: Private, raw: bool = False,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    from types import SimpleNamespace
    from sqlalchemy import text as sql_text
    from app.repositories import versions
    from app.services.parse_bundle import Bundles

    original = raw

    async def operation():
        async with api.transaction():
            await DocumentAccessService(api).resolve_document_context(document_id, kb_id)
            require_open_stage(DocumentStage.MARKDOWN)
            row = (await api.db.execute(sql_text("""
                SELECT mv.source_version_id, sv.revision, a.object_id, a.generation,
                       o.backend, o.object_key, o.checksum, o.size
                  FROM v5_document_markdown_versions mv
                  JOIN v5_document_source_versions sv ON sv.source_version_id=mv.source_version_id
                  JOIN v5_markdown_versions vm ON vm.artifact_id=mv.markdown_id
                  JOIN v5_artifacts a ON a.artifact_id=CASE WHEN :original THEN vm.parse_id ELSE mv.markdown_id END
                    AND a.doc_id=vm.doc_id AND a.state='verified'
                  JOIN stored_objects o ON o.object_id=a.object_id AND o.generation=a.generation
                 WHERE mv.document_id=:document AND mv.markdown_id=:markdown AND o.state='live'
                   AND (NOT :original OR a.snapshot->'compute'->'options'->>'structure_version' IS NOT NULL)
            """), {"document": document_id, "markdown": markdown_id, "original": original})).mappings().one_or_none()
            if row is None:
                raise LookupError(markdown_id)
        store_blobs = blobs(api)
        path = store_blobs.path_for(row["backend"], row["object_key"])
        if path.suffix.lower() in (".md", ".txt"):
            text_content = path.read_text(encoding="utf-8")
        else:
            raw, proof = versions.read(Bundles(api.store), SimpleNamespace(
                object_key=row["object_key"],
                checksum=bytes(row["checksum"]),
                size=row["size"],
            ))
            proof.check()
            if original:
                from app.services.structure_bundle import extract
                return extract(raw, "base.md").decode("utf8")
            if raw[:4] == b"PK\x03\x04":
                text_content, _, _ = versions.unpack(SimpleNamespace(id=markdown_id, data=raw))
            else:
                text_content = raw.decode("utf-8")
        return text_content
    content = await document_value(operation())
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={**NO_STORE, "X-Content-Type-Options": "nosniff"},
    )


@router.get("/documents/{document_id}/chunks", response_model=ChunkPage)
async def chunks(
    document_id: UUID, api: Private, chunker_id: Annotated[str, Query(max_length=64)],
    build_id: UUID | None = None,
    page_size: Annotated[int, Query(ge=1, le=100)] = 50,
    cursor: Annotated[int | None, Query(ge=0)] = None,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    async def operation():
        async with api.transaction():
            await DocumentAccessService(api).resolve_document_context(document_id, kb_id)
            require_open_stage(DocumentStage.CHUNK)
        return await documents(api).chunks(
            document_id, chunker_id=chunker_id, cursor=cursor, page_size=page_size, build_id=build_id,
        )
    return await document_response(api, operation(), denial="documents.chunks")


@router.get("/documents/{document_id}/chunks/{chunk_id}")
async def chunk_detail(document_id: UUID, chunk_id: UUID, build_id: UUID, api: Private,
                       embedding_id: UUID | None = None, kb_id: UUID | None = None):
    from asyncio import to_thread
    from sqlalchemy import text
    from app.services.retrieval_text import detail

    async def operation():
        async with api.transaction():
            doc, _ = await DocumentAccessService(api).resolve_document_context(document_id, kb_id)
            require_open_stage(DocumentStage.CHUNK)
            row = (await api.db.execute(text("""
                SELECT c.chunk_id,c.build_id,c.seq,c.text,c.sha,c.metadata,ea.snapshot
                  FROM v5_chunks c
                  JOIN v5_chunk_builds b ON b.build_id=c.build_id AND b.doc_id=:doc
                  JOIN v5_artifacts a ON a.artifact_id=b.build_id AND a.doc_id=b.doc_id AND a.state='verified'
                  LEFT JOIN v5_embeddings e ON e.build_id=b.build_id AND e.doc_id=b.doc_id
                       AND e.embedding_id=CAST(:embedding AS uuid)
                  LEFT JOIN v5_artifacts ea ON ea.artifact_id=e.embedding_id AND ea.doc_id=b.doc_id
                       AND ea.state='verified' AND ea.kind='embedding'
                 WHERE c.chunk_id=:chunk AND c.build_id=:build
                   AND (CAST(:embedding AS uuid) IS NULL OR ea.artifact_id IS NOT NULL)
            """), dict(doc=doc["processing_doc_id"], chunk=chunk_id, build=build_id,
                       embedding=embedding_id))).mappings().one_or_none()
            if row is None:
                raise LookupError(chunk_id)
            options = (await api.db.execute(text("""
                SELECT e.embedding_id,e.build_id,a.verified_at AS created_at,e.dim,
                       a.snapshot->'compute'->'model'->>'model' AS model,
                       coalesce(a.snapshot->'compute'->'source'->'projection'->>'version',
                                'identity/utf8') AS projection_version
                  FROM v5_embeddings e
                  JOIN v5_artifacts a ON a.artifact_id=e.embedding_id AND a.doc_id=e.doc_id
                 WHERE e.build_id=:build AND e.doc_id=:doc AND a.kind='embedding' AND a.state='verified'
                 ORDER BY a.verified_at DESC,e.embedding_id
            """), dict(doc=doc["processing_doc_id"], build=build_id))).all()
        result = await to_thread(detail, row, row["snapshot"], embedding_id)
        result["embeddings"] = [
            dict(embedding_id=item.embedding_id, build_id=item.build_id, created_at=item.created_at,
                 label=f"{item.model} · {item.dim}D", projection_version=item.projection_version)
            for item in options
        ]
        return result
    return await document_response(api, operation(), denial="documents.chunks")


@router.get("/documents/{document_id}/markdown-versions/{markdown_id}/images/{filename}")
async def markdown_image(document_id: UUID, markdown_id: UUID, filename: str, api: Private,
                         kb_id: UUID | None = None):
    from asyncio import to_thread
    from hashlib import sha256
    import re
    from sqlalchemy import text
    from app.repositories import versions
    from app.services.parse_bundle import Bundles
    from app.services.markdown_images import local_reference, read_local_image
    from app.services.infrastructure_clients import active_infrastructure
    from app.services.infrastructure_configuration import operation

    async def authorized():
        async with api.transaction():
            doc, _ = await DocumentAccessService(api).resolve_document_context(document_id, kb_id)
            require_open_stage(DocumentStage.MARKDOWN)
            if not re.fullmatch(r"[0-9a-f]{64}\.(?:png|jpe?g|webp)", filename):
                raise LookupError
            row = (await api.db.execute(text("""
                SELECT o.object_key,o.checksum,o.size,o.backend, vm.parse_id, a.doc_id
                  FROM v5_document_markdown_versions m
                  JOIN v5_artifacts a ON a.artifact_id=m.markdown_id AND a.doc_id=:doc AND a.state='verified'
                  LEFT JOIN v5_markdown_versions vm ON vm.artifact_id=a.artifact_id AND vm.doc_id=a.doc_id
                  JOIN stored_objects o ON (o.object_id,o.generation)=(a.object_id,a.generation)
                 WHERE m.document_id=:document AND m.markdown_id=:markdown
                   AND m.markdown_kind='mineru' AND o.state='live'
            """), dict(doc=doc["processing_doc_id"], document=document_id, markdown=markdown_id))).one_or_none()
            if not row:
                raise LookupError
        data, proof = await to_thread(versions.read, Bundles(api.store), row)
        proof.check()
        ref = re.search(r"!\[[^\]\n]*\]\((?:https?://[^/\s)]+)?/api/v1/assets/"
                        r"(documents/[a-f0-9]{32}/[a-f0-9]{32}/images/" + re.escape(filename) + r")\)",
                        data.decode("utf8"))
        if ref:
            return ref[1]
        if row.parse_id and await to_thread(local_reference, data, filename):
            return row.doc_id, row.parse_id
        raise LookupError

    key = await document_value(authorized())
    if isinstance(key, tuple):
        doc_id, parse_id = key
        async with api.transaction():
            parse = (await api.db.execute(text("""
                SELECT o.object_key,o.checksum,o.size,o.backend
                  FROM v5_artifacts a
                  JOIN stored_objects o USING(object_id,generation)
                 WHERE a.artifact_id=:id AND a.doc_id=:doc AND a.kind='parse'
                   AND a.state='verified' AND o.state='live' AND o.backend='local'
                   AND a.sha=o.checksum AND a.size=o.size
            """), dict(id=parse_id, doc=doc_id))).one_or_none()
        if not parse:
            raise HTTPException(404, "NOT_FOUND", headers=NO_STORE)
        data = await document_value(to_thread(read_local_image, Bundles(api.store), parse, filename))
    else:
        async with operation(("minio",)):
            runtime = active_infrastructure.get()
            client = runtime.minio()
            bucket = runtime.services["minio"][0].settings.assets_bucket

            def fetch():
                stream = client.get_object(bucket, key)
                try:
                    return stream.read(32 * 1024**2 + 1)
                finally:
                    stream.close()
                    stream.release_conn()
            try:
                data = await to_thread(fetch)
            except Exception:
                raise HTTPException(404, "NOT_FOUND", headers=NO_STORE) from None
        if len(data) > 32 * 1024**2 or sha256(data).hexdigest() != filename.split(".")[0]:
            raise HTTPException(404, "NOT_FOUND", headers=NO_STORE)
    if await document_value(authorized()) != key:
        raise HTTPException(404, "NOT_FOUND", headers=NO_STORE)
    media = {"jpg": "jpeg", "jpeg": "jpeg", "webp": "webp", "png": "png"}[filename.split(".")[1]]
    return Response(data, media_type="image/" + media, headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})


@router.get("/documents/{document_id}/history", response_model=list[ProcessingHistoryEvent])
async def history(
    document_id: UUID, api: Private,
    kb_id: Annotated[UUID | None, Query()] = None,
):
    return await document_response(
        api,
        upload_documents_service(api).history(document_id, kb_id),
        denial="documents.history",
    )


@router.post("/documents/bulk-update", response_model=BulkUpdateResponse, status_code=202)
async def bulk_update(api: Private):
    raise HTTPException(409, "PROCESSING_LOCKED", headers=NO_STORE)


@router.post(
    "/documents/{document_id}/retry",
    response_model=BulkUpdateItem,
    status_code=202,
)
async def retry_document(document_id: UUID, api: Private):
    raise HTTPException(409, "PROCESSING_LOCKED", headers=NO_STORE)


@router.delete("/documents/{document_id}", response_model=DeleteAccepted, status_code=202)
async def delete_document(
    document_id: UUID, api: Private, background: BackgroundTasks,
):
    service = DocumentDeletionService(
        api, blobs(api), IndexVersionService(factory()),
    )
    accepted_box: dict[str, DeleteAccepted] = {}

    async def start_delete():
        result = await service.start(document_id)
        accepted_box["value"] = result
        return result

    response = await respond(
        api, document_value(start_delete()), denial="documents.delete", status=202,
    )
    accepted = accepted_box["value"]

    async def progress(delete_service=service, job_id=accepted.job_id):
        # Durable rows make another request/worker able to resume this job if
        # the in-process task is interrupted.
        await delete_service.progress(job_id)

    background.add_task(progress)
    return response


@router.get("/document-deletions/{job_id}", response_model=DeleteStatus)
async def deletion_status(job_id: UUID, api: Private):
    service = DocumentDeletionService(api, blobs(api), IndexVersionService(factory()))
    return await respond(
        api, document_value(service.status(job_id)), denial="documents.deletion.status",
    )


@router.post("/document-deletions/{job_id}/retry", response_model=DeleteStatus, status_code=202)
async def retry_deletion(job_id: UUID, api: Private, background: BackgroundTasks):
    service = DocumentDeletionService(api, blobs(api), IndexVersionService(factory()))
    status_box: dict[str, DeleteStatus] = {}

    async def load_status():
        result = await service.status(job_id)
        status_box["value"] = result
        return result

    response = await respond(
        api, document_value(load_status()), denial="documents.deletion.retry", status=202,
    )
    if status_box["value"].state != "verified":
        background.add_task(service.progress, job_id)
    return response


@router.post("/retrieval/search", response_model=MultiRetrievalResponse)
async def multi_retrieval(request: MultiRetrievalRequest, api: Private):
    """Legacy response, using the same authorized current resources as the console."""
    from app.api.v5_retrieval import open_milvus_adapter
    from app.services.embedding_profile import load_embedding_profile_catalog
    from app.services.retrieval_console import RetrievalConsoleService
    from app.services.retrieval_runtime import default_query_embedding_transport

    try:
        async with open_milvus_adapter() as adapter:
            service = RetrievalConsoleService(api, adapter=adapter,
                                              transport=await default_query_embedding_transport())
            async with api.transaction():
                await service._authorized_kbs([request.kb_id])
                catalog = await load_embedding_profile_catalog(api.db)
                matches = [profile for profile in catalog.profiles
                           if profile.identity == request.embedding_identity and profile.executable]
                if len(matches) != 1:
                    raise RetrievalUnavailable("EMBEDDING_NOT_ENABLED", "模型不存在或身份不唯一")
            return await service.compatibility_search(request, matches[0])
    except RetrievalUnavailable as exc:
        raise HTTPException(exc.status, detail=exc.code, headers=NO_STORE) from None

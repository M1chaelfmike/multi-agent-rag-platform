"""Execute durable document update jobs through the existing S7.3-S7.6 services."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
from types import SimpleNamespace
from uuid import UUID, uuid4

from anyio import to_thread
from sqlalchemy import func, select, text

from app.repositories import versions as version_repo
from app.services import retrieval_text, structure_bundle
from app.schemas.dynamic_configuration import ConfigurationError
from app.core.config import get_settings
from app.services.asset_storage import Unavailable
from app.services.authentication import PrincipalContext
from app.services.authorization import Checks, Policy, ResourcePredicates
from app.services.document_stages import (
    DocumentStage, EXECUTABLE_STAGES, complete_vector_target,
    get_max_open_stage, stage_index,
)
from app.services.processing_events import record_processing_event
from app.services import embedding_real_checkpoint as provider_checkpoint
from app.services import embedding_real_contract as provider_contract
from app.services.chunk_builds import ChunkBuildService
from app.services.dense_build import DenseBuild
from app.services.dense_milvus import MilvusDense
from app.services.dense_resources import DenseResourceService
from app.services.provider_configuration import embedding_execution, execution_provider
from app.services.document_management import (
    DocumentService, EmbeddingComputation, enabled_embeddings,
)
from app.services.document_publication import DocumentPublicationService
from app.services.document_storage import DocumentBlobStore
from app.services.embedding_profile import (
    EmbeddingProfile,
    profile_from_computation,
    resolve_default_embedding_profile,
)
from app.services.embedding_resources import (
    embeddings_for_profile,
    valid_sealed_dense_for_embedding,
)
from app.services.embedding_contract import Space
from app.services.embedding_foundation import MockEmbeddings
from app.services.embedding_provider_runtime import ProviderEmbeddings
from app.services.index_version_contract import PROVIDER_TARGET_SPACE
from app.services.index_versions import IndexVersionService
from app.services.parse_bundle import Bundles
from app.services.private_assets import Assets, Unauthorized
from app.services.processing_worker import Claim, Lost
from app.services.siliconflow_embedding import (
    EmbeddingProviderError, MAX_REQUEST_INPUTS, embed_many,
    input_sha256 as provider_input_sha256,
)


logger = logging.getLogger(__name__)


class DocumentWorkerError(RuntimeError):
    def __init__(self, code: str, message: str | None = None):
        self.code = code
        super().__init__(message or code)


class _JobCancelled(Exception):
    """Raised when a running job has a pending cancellation request."""


def _ai_error_code(error: Exception) -> str:
    from app.services.document_ai import Blocked
    from app.services.model_registry import ModelError

    if isinstance(error, (Blocked, ModelError)) and re.fullmatch(r"[A-Z][A-Z0-9_]{1,79}", str(error)):
        return str(error)
    return "DOCUMENT_AI_GENERATION_FAILED"


class _AnchorPolicy(ResourcePredicates):
    """Grant access strictly to the internal hidden anchor KB & processing doc.

    Only instantiated by DocumentUpdateCoordinator AFTER real-time V5 ACL checks
    on v5_documents / v5_document_kb_links / v5_knowledge_bases have succeeded.
    """

    def __init__(self, actor_id: UUID, anchor_kb_id: UUID, processing_doc_id: UUID):
        super().__init__(actor_id)
        self._anchor_kb_id = anchor_kb_id
        self._processing_doc_id = processing_doc_id

    def library(self, action):
        from app.models.knowledge import KnowledgeBase
        return KnowledgeBase.kb_id == self._anchor_kb_id

    def document(self, *actions):
        from app.models.knowledge import KBDocument
        return KBDocument.kb_document_id == self._processing_doc_id


class _JobAssets(Assets):
    """Use the requesting user's ACLs under an authenticated internal worker."""

    def __init__(
        self, db, actor: PrincipalContext, originals, *,
        anchor_kb_id: UUID | None = None, processing_doc_id: UUID | None = None,
    ):
        super().__init__(db, actor, "", originals)
        if anchor_kb_id is not None and processing_doc_id is not None:
            self.policy = _AnchorPolicy(actor.principal_id, anchor_kb_id, processing_doc_id)

    async def authenticate(self, *, share=False):
        active = await self.db.scalar(text("""
            SELECT EXISTS(
              SELECT 1 FROM principals
               WHERE principal_id=:actor AND kind='user' AND status='active'
                 AND auth_epoch=:epoch
            )
        """), {"actor": self.owner, "epoch": self.actor.auth_epoch})
        if not active:
            raise Unauthorized


@dataclass(frozen=True)
class MaterializedMarkdown:
    markdown_id: UUID
    markdown_id_artifact: UUID
    run_id: UUID | None
    kind: str
    reused: bool = False
    reused_from_job_id: UUID | None = None
    reused_from_run_number: int | None = None
    structure: dict | None = None


class ExistingPdfParser:
    """Default runtime adapter: reuse the completed MinerU/checkpoint pipeline."""

    async def parse(self, pdf: bytes, filename: str, *, expected=None, quality=False) -> tuple[str, bytes]:
        from app.services.document_pipeline_service import run_document_pipeline
        from app.services.infrastructure_configuration import operation

        from app.services.model_egress import recheck_worker
        await recheck_worker()
        async with operation(("mineru", "minio")) as settings:
            if expected is not None and expected != structure_bundle.parser_key(
                settings.MINERU_API_BASE_URL, settings.MINERU_BACKEND, settings.MINERU_VLM_SERVER_URL,
            ):
                raise DocumentWorkerError("MINERU_COMPUTATION_CHANGED")
            batch_id, document_id = uuid4().hex, uuid4().hex
            for folder in (settings.task_dir, settings.upload_dir):
                Path(folder).mkdir(parents=True, exist_ok=True)
            batch_path = Path(settings.task_dir) / f"{batch_id}.json"
            batch_path.write_text(json.dumps({
                "batch_id": batch_id,
                "documents": [{"document_id": document_id, "filename": filename}],
            }), encoding="utf8")
            pdf_dir = Path(settings.upload_dir) / batch_id
            pdf_dir.mkdir(parents=True, exist_ok=True)
            (pdf_dir / f"{document_id}.pdf").write_bytes(pdf)
            state = await run_document_pipeline(settings, batch_id, document_id)
            if state.get("status") != "completed" or not state.get("final_markdown"):
                raise DocumentWorkerError("PDF_PIPELINE_FAILED")
            archive = settings.mineru_dir / batch_id / document_id / "result.zip"
            markdown = Path(state["final_markdown"]).read_text(encoding="utf8")
            if expected is not None:
                manifest = json.loads(archive.with_name("minio_manifest.json").read_text(encoding="utf8"))
                owned = {item["object_key"] for item in manifest["images"]}
                # A managed HTML src ends at the attribute boundary. Preserve the
                # ownership check for every asset, including unrecognized syntax.
                pattern = (r"""/api/v1/assets/(documents/[^)\s"'>]+)""" if quality
                           else r"/api/v1/assets/(documents/[^)\s]+)")
                for key in re.findall(pattern, markdown):
                    if key not in owned or not key.startswith(f"documents/{batch_id}/{document_id}/images/"):
                        raise DocumentWorkerError("UNREGISTERED_PARSER_IMAGE")
            return markdown, archive.read_bytes()


class DocumentUpdateCoordinator:
    """One durable Document job at a time, invoked by the existing Worker loop."""

    def __init__(self, factory, originals, blobs: DocumentBlobStore, *, adapter,
                 pdf_parser=None, lease_seconds: int = 180,
                 embeddings: list[EmbeddingComputation] | None = None,
                 provider_batch=None, provider_checkpoint_sha256: str | None = None):
        if not 30 <= lease_seconds <= 900:
            raise ValueError("lease_seconds must be in [30,900]")
        self.factory = factory
        self.originals = originals
        self.blobs = blobs
        self.adapter = adapter
        self.pdf_parser = pdf_parser or ExistingPdfParser()
        self.lease_seconds = lease_seconds
        self.embeddings = tuple(embeddings) if embeddings is not None else None
        self.provider_batch = provider_batch
        self.provider_checkpoint_sha256 = provider_checkpoint_sha256

    @asynccontextmanager
    async def _milvus_adapter(self):
        if self.adapter is not None:
            yield self.adapter
            return
        from app.db.bootstrap_runtime import bootstrap_store
        from app.services.infrastructure_clients import active_infrastructure
        from app.services.infrastructure_configuration import operation

        if bootstrap_store().managed:
            async with operation(("milvus",)):
                current = active_infrastructure.get()
                if current is None or "milvus" not in current.services:
                    raise DocumentWorkerError(
                        "MILVUS_UNAVAILABLE", "Milvus infrastructure context missing",
                    )
                adapter = MilvusDense.from_operation(current, batch_size=128)
                try:
                    yield adapter
                finally:
                    adapter.close()
            return
        raise DocumentWorkerError("MILVUS_UNAVAILABLE", "Milvus adapter is not configured")

    async def _materialize_vlm_caption(
        self,
        document_id: UUID,
        source_version_id: UUID,
        markdown_id: UUID,
        *,
        force_rebuild: bool,
        actor_id: UUID,
        vlm_model_id: str | None = None, modern: bool = True, rules=None, job_id: UUID | None = None,
    ) -> tuple[UUID, dict, bool]:
        """Generate VLM image captions and seal a new immutable Markdown version if images exist."""
        from app.repositories import versions as vrepo
        from app.services.infrastructure_clients import active_infrastructure
        from app.services.infrastructure_configuration import operation
        from app.services.vlm_caption_service import (
            B4_PROMPT_VERSION,
            _text_language,
            caption_context_plan,
        )
        from app.services.vlm_prompts import caption_label, chart_prompt, fixed_caption_prompt

        settings = get_settings()
        generation = structure_bundle.caption_generation(rules or {})
        max_tokens = generation.max_tokens
        prompt_version = (rules or {}).get("prompt") or settings.VLM_PROMPT_VERSION or B4_PROMPT_VERSION
        caption_language = (rules or {}).get("language") or getattr(settings, "VLM_CAPTION_LANGUAGE", "auto") or "auto"

        img_re = re.compile(
            r"!\[([^\]]*)\]\(((?:https?://[^)\s]+)?/api/v1/assets/(documents/[a-f0-9]{32}/[a-f0-9]{32}/images/[a-f0-9]{64}\.(?:jpeg|jpg|png|webp)))\)"
        )
        caption_block_re = re.compile(
            r"\n+> \*\*(?:"
            r"图片说明\*\*："
            r"|图片解读(?:（AI 生成，待核验）)?："
            r"|Image description:"
            r")\*{0,2}[ \t]*[^\n]*(?:\n> [^\n]*)*"
        )
        from app.services.chunking import captions as attachment
        implementation_rev = ((rules or {}).get("caption", structure_bundle.CAPTION_VERSION)
                              if modern else "vlm-caption-v3")
        quality = implementation_rev == attachment.CAPTION_REV

        async with self.factory() as db:
            md_row = (await db.execute(text("""
                SELECT mv.markdown_id, mv.markdown_kind, a.object_id, a.generation,
                       vm.parse_id, vm.caption_set_id,
                       o.object_key, o.checksum, o.size
                  FROM v5_document_markdown_versions mv
                  JOIN v5_artifacts a ON a.artifact_id=mv.markdown_id
                  JOIN v5_markdown_versions vm ON vm.artifact_id=a.artifact_id AND vm.doc_id=a.doc_id
                  JOIN stored_objects o ON o.object_id=a.object_id AND o.generation=a.generation
                 WHERE mv.document_id=:doc AND mv.markdown_id=:mid AND mv.source_version_id=:sv
                   AND o.state='live' AND a.state='verified'
            """), {"doc": document_id, "mid": markdown_id, "sv": source_version_id})).mappings().one_or_none()
            if md_row is None:
                raise DocumentWorkerError("MARKDOWN_ARTIFACT_MISSING")

            raw, proof = vrepo.read(Bundles(self.originals), SimpleNamespace(
                object_key=md_row["object_key"],
                checksum=bytes(md_row["checksum"]),
                size=md_row["size"],
            ))
            proof.check()
            if raw[:4] == b"PK\x03\x04":
                md_text, _, _ = vrepo.unpack(SimpleNamespace(id=markdown_id, data=raw))
            else:
                md_text = raw.decode("utf-8")

            if modern and md_row["markdown_kind"] != "mineru":
                return markdown_id, {"skipped": True, "reason": "no_trusted_images"}, False

            # Detect language from the source Markdown, without prior generated captions.
            cleaned = md_text if modern else caption_block_re.sub("", md_text)
            refs = (list(attachment.managed_refs(cleaned)) if quality else
                    [(m.group(3), m.group(2)) for m in img_re.finditer(cleaned)])
            if not refs:
                return markdown_id, {"skipped": True, "reason": "no_images", "captioned_images": 0}, False
            image_refs_by_key: dict[str, str] = {}
            for key, ref in refs:
                image_refs_by_key.setdefault(key, ref)

            model_row = await caption_model(db, vlm_model_id)
            try:
                runtime = await execution_provider(model_row["provider_id"], "vlm_caption")
            except ConfigurationError as error:
                raise DocumentWorkerError(str(error)) from None
            endpoint = runtime.endpoint
            from app.services.model_availability import model_policy_digest
            from app.services.model_directory import require_eligible
            from app.services.provider_configuration import provider_operation
            async with provider_operation(fresh=True) as scoped:
                checked = require_eligible(scoped, model_row)
                if (checked.endpoint != endpoint or checked.provider_revision != runtime.revision
                        or model_policy_digest(checked) != model_row["verified_policy"]):
                    raise DocumentWorkerError("VLM_CAPTION_MODEL_UNAVAILABLE")

        # Fetch unique image bytes from MinIO assets_bucket
        unique_keys = list(image_refs_by_key)
        image_bytes: dict[str, bytes] = {}
        async with operation(("minio",)):
            cur = active_infrastructure.get()
            mc = cur.minio()
            assets_bucket = cur.services["minio"][0].settings.assets_bucket
            for obj_key in unique_keys:
                def _dl(key=obj_key):
                    resp = mc.get_object(assets_bucket, key)
                    try:
                        return resp.read()
                    finally:
                        resp.close()
                        resp.release_conn()
                image_bytes[obj_key] = await to_thread.run_sync(_dl)
                if modern and sha256(image_bytes[obj_key]).hexdigest() != Path(obj_key).stem:
                    raise DocumentWorkerError("VLM_IMAGE_HASH_MISMATCH")

        # Call VLM for each unique image
        captions: dict[str, str] = {}
        caption_languages: dict[str, str | None] = {}
        fixed = fixed_caption_prompt(prompt_version)
        if fixed:
            caption_language = fixed[2]
            caption_plan = dict.fromkeys(image_refs_by_key.values(), fixed)
        else:
            caption_plan = caption_context_plan(
                (attachment.prompt_source(cleaned) if quality else cleaned).splitlines(),
                list(image_refs_by_key.values()),
                prompt_version=prompt_version,
                configured_language=caption_language,
            )
            if modern:
                caption_plan = {ref: (context, chart_prompt(prompt), language)
                                for ref, (context, prompt, language) in caption_plan.items()}
                prompt_version += "+chart-v1"
        wire = caption_parameters(checked, generation)
        frozen = dict(vlm_max_tokens=max_tokens, vlm_thinking=generation.thinking,
                      vlm_temperature=generation.temperature)
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
        identity = caption_identity(
            model_row, endpoint, (source_version_id, md_row["parse_id"], md_row["caption_set_id"]),
            cleaned, prompt_version, caption_language,
            [(key, sha256(data).hexdigest(), caption_plan[image_refs_by_key[key]][1])
             for key, data in image_bytes.items()], implementation=implementation_rev,
            parameters=wire, adapter=checked.adapter if generation.thinking is not None else None,
        )
        if not force_rebuild and caption_revision(model_row) and md_row["parse_id"] and md_row["caption_set_id"]:
            async with self.factory() as db:
                existing = await db.scalar(text("""
                    SELECT mv.markdown_id FROM v5_document_markdown_versions mv
                      JOIN v5_artifacts a ON a.artifact_id=mv.markdown_id
                      JOIN stored_objects o ON (o.object_id,o.generation)=(a.object_id,a.generation)
                     WHERE mv.document_id=:doc AND mv.source_version_id=:sv
                       AND a.implementation_rev=:impl AND a.state='verified' AND o.state='live'
                       AND a.snapshot->'compute'->'options'->>'caption_identity'=:identity
                       AND COALESCE(a.snapshot->'compute'->'options'->'vlm_max_tokens',
                                    to_jsonb(CAST(:legacy AS integer))) = to_jsonb(CAST(:limit AS integer))
                       AND (a.snapshot->'compute'->'options'->>'vlm_thinking') IS NOT DISTINCT FROM CAST(:thinking AS text)
                       AND COALESCE(a.snapshot->'compute'->'options'->'vlm_temperature',
                                    to_jsonb(CAST(:default_temp AS float8))) = to_jsonb(CAST(:temperature AS float8))
                     ORDER BY mv.created_at DESC LIMIT 1
                """), dict(doc=document_id, sv=source_version_id, impl=implementation_rev, identity=identity,
                           legacy=structure_bundle.LEGACY_VLM_MAX_TOKENS, limit=max_tokens,
                           default_temp=structure_bundle.CAPTION_TEMPERATURE,
                           thinking=generation.thinking, temperature=generation.temperature))
            if existing:
                return existing, {"reused": True, "vlm_model_id": str(model_row["id"])}, True

        def checked_text(content, language):
            if not isinstance(content, str) or "\x00" in content:
                raise DocumentWorkerError("VLM_CAPTION_EMPTY")
            normalized = " ".join(line.strip() for line in content.splitlines() if line.strip())
            if not re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", normalized).strip():
                raise DocumentWorkerError("VLM_CAPTION_EMPTY")
            if language in ("en", "zh"):
                detected = _text_language(normalized)
                if detected in ({"en", "zh"} - {language}):
                    raise DocumentWorkerError(
                        "VLM_CAPTION_LANGUAGE_MISMATCH",
                        f"expected {language}, got {detected}",
                    )
            return normalized

        checkpoint = None
        resumed = 0
        if modern and job_id is not None:
            from app.services.caption_checkpoint import CaptionCheckpoint
            from app.db.bootstrap_runtime import bootstrap_store
            checkpoint = CaptionCheckpoint.create(bootstrap_store(), job_id, markdown_id, identity, runtime.revision)
        async with caption_client(runtime) as client:
            for obj_key, data in image_bytes.items():
                image_ref = image_refs_by_key[obj_key]
                _, prompt, language = caption_plan[image_ref]
                caption_languages[obj_key] = language
                ext = Path(obj_key).suffix.lower()
                mime = mime_map.get(ext, "image/jpeg")
                b64 = base64.b64encode(data).decode("ascii")
                payload = {
                    "model": model_row["api_model_name"],
                    **wire,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": prompt,
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                                },
                            ],
                        }
                    ],
                }
                from app.services.model_attempt import attempt
                from app.services.model_egress import recheck_worker, require_target
                await recheck_worker()
                require_target(runtime.provider, endpoint)
                if checkpoint and (saved := checkpoint.read(obj_key)):
                    captions[obj_key] = checked_text(saved, language)
                    resumed += 1
                    continue
                async with attempt(provider_id=runtime.provider, model_id=model_row["id"],
                                   model_name=model_row["api_model_name"], purpose="vlm_caption") as metric:
                    resp = await client.post(
                        f"{endpoint}/chat/completions",
                        json=payload,
                    )
                    if resp.status_code != 200:
                        raise DocumentWorkerError(
                            "VLM_CAPTION_FAILED",
                            f"VLM 图片分析请求失败 (HTTP {resp.status_code})",
                        )
                    result = resp.json()
                    if not isinstance(result, dict):
                        raise DocumentWorkerError("VLM_CAPTION_INCOMPLETE")
                    metric["usage"] = result.get("usage")
                    choices = result.get("choices")
                    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                        raise DocumentWorkerError("VLM_CAPTION_INCOMPLETE")
                    choice = choices[0]
                    message = choice.get("message")
                    if ((modern or "finish_reason" in choice) and choice.get("finish_reason") != "stop"
                            or not isinstance(message, dict) or message.get("refusal")
                            or message.get("tool_calls") or message.get("function_call")
                            or message.get("role", "assistant") != "assistant"):
                        raise DocumentWorkerError("VLM_CAPTION_INCOMPLETE")
                    content = message.get("content")
                    normalized = checked_text(content, language)
                    captions[obj_key] = normalized
                    if checkpoint:
                        checkpoint.write(obj_key, normalized)

        # Insert fresh captions after the corresponding image links.
        def _inject(match: re.Match) -> str:
            key = match.group(3)
            cap = captions.get(key)
            if not cap:
                return match.group(0)
            if modern:
                # A generated caption cannot grant access to another object.
                cap = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", cap)
            label = caption_label(caption_languages.get(key))
            return f"{match.group(0)}\n\n> **{label}** {cap}"
        if quality:
            captioned_md, manifest = attachment.enhance(cleaned, {
                url: re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", captions[key])
                for key, url in refs if key in captions
            })
        else:
            captioned_md = img_re.sub(_inject, cleaned)

        # Register a real immutable V5 Markdown artifact and publish a new version
        md_bytes = captioned_md.encode("utf-8")
        md_sha = sha256(md_bytes).digest()
        async with self.factory.begin() as db:
            base = (await db.execute(text("""
                SELECT d.kb_document_id, d.publish_generation,
                       vm.parse_id, vm.caption_set_id,
                       p.sha AS parse_sha, cs.sha AS caption_set_sha,
                       a.sha AS markdown_sha,
                       r.run_id AS base_run_id, r.actor_id, r.content_id,
                       r.service_id, r.service_epoch, r.actor_epoch
                  FROM v5_documents v
                  JOIN kb_documents d ON d.kb_document_id=v.processing_doc_id
                  JOIN v5_artifacts a
                    ON a.artifact_id=:mid AND a.doc_id=d.kb_document_id
                  JOIN v5_markdown_versions vm
                    ON vm.artifact_id=a.artifact_id AND vm.doc_id=a.doc_id
                  JOIN v5_artifacts p
                    ON p.artifact_id=vm.parse_id AND p.doc_id=a.doc_id
                  JOIN v5_artifacts cs
                    ON cs.artifact_id=vm.caption_set_id AND cs.doc_id=a.doc_id
                  JOIN v5_stages s
                    ON s.stage_id=a.producer_id AND s.doc_id=a.doc_id
                  JOIN v5_runs r
                    ON r.run_id=s.run_id AND r.doc_id=a.doc_id
                 WHERE v.document_id=:doc
                 FOR UPDATE OF d
            """), {"doc": document_id, "mid": markdown_id})).mappings().one_or_none()
            if base is None:
                raise DocumentWorkerError("MARKDOWN_ARTIFACT_MISSING")

            processing_doc = base["kb_document_id"]
            generation = int(await db.scalar(text("""
                SELECT greatest(
                    :current,
                    COALESCE(
                        (SELECT max(publish_generation) FROM v5_runs WHERE doc_id=:doc),
                        0
                    )
                ) + 1
            """), {
                "current": int(base["publish_generation"]),
                "doc": processing_doc,
            }))
            run_id, stage_id, attempt_id, version_id = uuid4(), uuid4(), uuid4(), uuid4()
            claim = Claim(run_id, stage_id, attempt_id, 1, f"{run_id.hex}/{stage_id.hex}/{attempt_id.hex}/1")
            new_md_id = uuid4()
            obj_id = uuid4()
            request_key = (
                f"vlm-md:{source_version_id.hex}:{markdown_id.hex[:12]}:{run_id.hex[:8]}"
            )
            parents = [
                ["parse", str(base["parse_id"]), bytes(base["parse_sha"]).hex()],
                ["set", str(base["caption_set_id"]), bytes(base["caption_set_sha"]).hex()],
                ["parent", str(markdown_id), bytes(base["markdown_sha"]).hex()],
            ]
            markdown_spec = vrepo.compute("markdown", parents)
            markdown_spec.update(
                implementation=implementation_rev,
                model={
                    "id": str(model_row["id"]),
                    "identity_id": str(model_row["identity_id"]),
                    "provider": model_row["provider_id"],
                    "revision": caption_revision(model_row),
                    "api_model_name": model_row["api_model_name"],
                },
                options={
                    **({"caption_manifest": manifest} if quality else {}),
                    "caption_identity": identity,
                    **frozen,
                    "captioned_images": len(captions),
                    "prompt_version": prompt_version,
                    "caption_language": caption_language,
                },
            )

            await db.execute(text("""
                INSERT INTO v5_runs(
                    run_id,doc_id,actor_id,content_id,request_key,request_digest,
                    target,mode,snapshot,publish_generation,publish_eligible,
                    run_state,service_id,service_epoch,actor_epoch,delegated_action,
                    completed_mask,source_version_id
                ) VALUES(
                    :run,:doc,:actor,:content,:key,:digest,2,'vlm',
                    CAST(:snapshot AS jsonb),:generation,false,'running',
                    :service,:service_epoch,:actor_epoch,'process',3,:source
                )
            """), {
                "run": run_id, "doc": processing_doc, "actor": base["actor_id"],
                "content": base["content_id"], "key": request_key,
                "digest": sha256(request_key.encode()).digest(),
                "snapshot": json.dumps({
                    "markdown_kind": "vlm_captioned",
                    "base_markdown_id": str(markdown_id),
                    "vlm_model_id": str(model_row["id"]),
                    "vlm_model_name": model_row["api_model_name"],
                    "provider_id": model_row["provider_id"],
                    "provider_revision": runtime.revision,
                    "caption_identity": identity,
                    **frozen,
                    "captioned_images": len(captions),
                    "prompt_version": prompt_version,
                    "caption_language": caption_language,
                }),
                "generation": generation,
                "service": base["service_id"],
                "service_epoch": base["service_epoch"],
                "actor_epoch": base["actor_epoch"],
                "source": source_version_id,
            })
            await db.execute(text("""
                INSERT INTO v5_stages(
                    stage_id,doc_id,run_id,step,partition,fp,due,priority,
                    state,attempt_count,fencing_token
                ) VALUES(
                    :stage,:doc,:run,'vlm_markdown','root',:digest,clock_timestamp(),0,
                    'waiting',0,0
                )
            """), {
                "stage": stage_id, "doc": processing_doc, "run": run_id,
                "digest": md_sha,
            })
            await db.execute(text("""
                INSERT INTO v5_attempts(
                    attempt_id,run_id,stage_id,worker_id,instance_id,fencing_token,
                    namespace,heartbeat,lease_expires_at,state,progress,
                    publication_digest
                ) VALUES(
                    :attempt,:run,:stage,:service,:instance,1,:namespace,
                    clock_timestamp(),clock_timestamp()+interval '5 minutes',
                    'succeeded',100,:digest
                )
            """), {
                "attempt": attempt_id, "run": run_id, "stage": stage_id,
                "service": base["service_id"], "instance": uuid4(),
                "namespace": claim.namespace, "digest": md_sha,
            })
            await db.execute(text("""
                UPDATE v5_stages
                   SET current_attempt_id=:attempt,state='running',
                       attempt_count=1,fencing_token=1
                 WHERE stage_id=:stage
            """), {"attempt": attempt_id, "stage": stage_id})

            storage_generation = await db.scalar(text(
                "SELECT nextval('storage_generation')"
            ))
            key = f"{claim.namespace}/{obj_id.hex}.{storage_generation}.zip"
            await db.execute(text("""
                INSERT INTO stored_objects(
                    object_id,generation,backend,object_key,object_version,
                    checksum,size,state,attempt_id,rev
                ) VALUES(
                    :object,:generation,'local',:key,:version,:sha,:size,
                    'staged',:attempt,0
                )
            """), {
                "object": obj_id, "generation": storage_generation,
                "key": key, "version": str(storage_generation),
                "sha": md_sha, "size": len(md_bytes), "attempt": attempt_id,
            })
            await to_thread.run_sync(Bundles(self.originals).seal, key, md_bytes)
            obj = (await db.execute(text("""
                SELECT * FROM stored_objects WHERE object_id=:object
            """), {"object": obj_id})).one()
            await vrepo.register(
                db, claim, processing_doc,
                vrepo.Node(new_md_id, markdown_spec, md_bytes, obj, None),
            )
            await db.execute(text("""
                INSERT INTO v5_stage_artifacts(
                    doc_id,stage_id,direction,slot,artifact_id
                ) VALUES(:doc,:stage,'output','markdown/root',:artifact)
            """), {
                "doc": processing_doc, "stage": stage_id, "artifact": new_md_id,
            })
            await db.execute(text("""
                UPDATE v5_versions SET state='history'
                 WHERE doc_id=:doc AND state='published'
            """), {"doc": processing_doc})
            await db.execute(text("""
                INSERT INTO v5_versions(
                    version_id,doc_id,run_id,publish_generation,milestone,
                    parse_id,markdown_id,state
                ) VALUES(
                    :version,:doc,:run,:generation,2,:parse,:markdown,'published'
                )
            """), {
                "version": version_id, "doc": processing_doc, "run": run_id,
                "generation": generation, "parse": base["parse_id"],
                "markdown": new_md_id,
            })
            await db.execute(text("""
                INSERT INTO pins(
                    pin_id,version_id,object_id,generation,purpose
                ) VALUES(
                    :pin,:version,:object,:generation,'publication'
                )
            """), {
                "pin": uuid4(), "version": version_id,
                "object": obj_id, "generation": storage_generation,
            })
            await db.execute(text("""
                UPDATE kb_documents
                   SET display_version_id=:version,target_run_id=NULL,
                       publish_generation=:generation,rev=rev+1
                 WHERE kb_document_id=:doc
            """), {
                "version": version_id,
                "generation": generation,
                "doc": processing_doc,
            })
            await db.execute(text("""
                UPDATE v5_stages
                   SET state='succeeded',current_attempt_id=NULL,
                       winner_id=:attempt,rev=rev+1
                 WHERE stage_id=:stage
            """), {"attempt": attempt_id, "stage": stage_id})
            await db.execute(text("""
                UPDATE v5_runs
                   SET run_state='succeeded',completed_mask=3,
                       publish_eligible=false,rev=rev+1
                 WHERE run_id=:run
            """), {"run": run_id})
            # Keep the base parse kind in the constrained column; the VLM
            # artifact is identified by its implementation_rev.
            await db.execute(text("""
                INSERT INTO v5_document_markdown_versions(
                    document_id,source_version_id,markdown_id,pipeline_run_id,
                    markdown_kind,created_at
                ) VALUES(
                    :document,:source,:markdown,:run,:kind,clock_timestamp()
                )
            """), {
                "document": document_id,
                "source": source_version_id,
                "markdown": new_md_id,
                "run": run_id,
                "kind": md_row["markdown_kind"],
            })

        if checkpoint:
            checkpoint.discard(image_bytes)
        return new_md_id, {
            "resumed_images": resumed,
            "captioned_images": len(captions),
            "vlm_model_id": str(model_row["id"]),
            "vlm_model_name": model_row["display_name"],
            "base_markdown_id": str(markdown_id),
            "markdown_kind": md_row["markdown_kind"],
            "prompt_version": prompt_version,
            "caption_language": caption_language,
        }, False

    async def _internal_service(self, db) -> tuple[UUID, int]:
        row = (await db.execute(text("""
            SELECT p.principal_id,p.auth_epoch
              FROM principals p
             WHERE p.kind='service' AND p.issuer='internal' AND p.status='active'
               AND p.subject LIKE 'mineru-%'
             ORDER BY (p.subject='mineru-' || replace(p.principal_id::text,'-','')) DESC,
                      p.principal_id LIMIT 1
        """))).mappings().one_or_none()
        if row is not None:
            return row["principal_id"], row["auth_epoch"]
        service_id = uuid4()
        await db.execute(text("""
            INSERT INTO principals(
                principal_id,issuer,subject,kind,status,auth_epoch
            ) VALUES(:id,'internal',:subject,'service','active',0)
        """), {"id": service_id, "subject": "mineru-" + service_id.hex})
        return service_id, 0

    async def _claim(self, service_id: UUID):
        token = uuid4()
        async with self.factory.begin() as db:
            return (await db.execute(text("""
                WITH candidate AS (
                    SELECT job_id
                      FROM v5_document_update_jobs
                     WHERE state='queued'
                        OR (state='running' AND
                            (lease_expires_at IS NULL
                             OR lease_expires_at<=clock_timestamp()))
                     ORDER BY created_at,job_id
                     FOR UPDATE SKIP LOCKED
                     LIMIT 1
                )
                UPDATE v5_document_update_jobs j
                   SET state='running',worker_id=:worker,lease_token=:token,
                       started_at=COALESCE(started_at,clock_timestamp()),
                       attempt_count=attempt_count+1,
                       heartbeat_at=clock_timestamp(),
                       lease_expires_at=clock_timestamp()
                         +CAST(:ttl AS integer)*interval '1 second',
                       last_error=NULL
                  FROM candidate
                 WHERE j.job_id=candidate.job_id
                RETURNING j.*
            """), {
                "worker": service_id, "token": token, "ttl": self.lease_seconds,
            })).mappings().one_or_none()

    async def _heartbeat(self, job_id: UUID, token: UUID):
        async with self.factory.begin() as db:
            ok = await db.scalar(text("""
                UPDATE v5_document_update_jobs
                   SET heartbeat_at=clock_timestamp(),
                       lease_expires_at=clock_timestamp()
                         +CAST(:ttl AS integer)*interval '1 second'
                 WHERE job_id=:job AND state='running' AND lease_token=:token
                RETURNING job_id
            """), {"ttl": self.lease_seconds, "job": job_id, "token": token})
            if not ok:
                raise Lost("document job lease changed")

    async def _pulse(self, job_id: UUID, token: UUID, stopped: asyncio.Event):
        while not stopped.is_set():
            try:
                await asyncio.wait_for(stopped.wait(), timeout=self.lease_seconds / 3)
            except TimeoutError:
                try:
                    await self._heartbeat(job_id, token)
                except Exception:
                    return

    async def _load_source(self, db, document_id: UUID, source_version_id: UUID):
        return (await db.execute(text("""
            SELECT s.*,v.processing_doc_id,s.extension AS document_extension,
                   o.backend,o.object_key,o.state AS object_state
              FROM v5_document_source_versions s
              JOIN v5_documents v USING(document_id)
              JOIN contents c ON c.content_id=s.content_id
              JOIN stored_objects o ON o.object_id=c.object_id
                   AND o.generation=c.generation
             WHERE s.document_id=:document
               AND s.source_version_id=:source
        """), {"document": document_id, "source": source_version_id})).mappings().one_or_none()

    async def _materialize_markdown(
        self, document_id: UUID, source_version_id: UUID, *,
        force_rebuild: bool = False, actor_id: UUID | None = None, modern: bool = True, parser_key=None, quality=False,
    ) -> MaterializedMarkdown:
        rule = structure_bundle.STRUCTURE_VERSION if modern else ""
        parser_key = parser_key or ""
        summary, archive, envelope = None, None, b"{}"
        async with self.factory.begin() as db:
            if not force_rebuild:
                existing = (await db.execute(text("""
                    SELECT m.markdown_id, m.pipeline_run_id, m.markdown_kind,
                           a.object_id AS markdown_id_artifact,
                           a.snapshot->'compute'->'options'->'structure' AS structure
                      FROM v5_document_markdown_versions m
                      JOIN v5_artifacts a
                        ON a.doc_id=(SELECT processing_doc_id FROM v5_documents
                                      WHERE document_id=m.document_id)
                       AND a.artifact_id=m.markdown_id
                       AND a.state='verified'
                      JOIN stored_objects o
                        ON o.object_id=a.object_id AND o.generation=a.generation
                       AND o.state='live'
                     WHERE m.document_id=:document
                       AND m.source_version_id=:source
                       AND coalesce(a.snapshot->'compute'->'options'->'structure'->>'version','')=:rule
                       AND coalesce(a.snapshot->'compute'->'options'->>'parser','')=:parser
                       AND (a.snapshot->'compute'->'options'->>'caption_identity') IS NULL
                     ORDER BY m.created_at DESC LIMIT 1
                """), {
                    "document": document_id, "source": source_version_id, "rule": rule, "parser": parser_key,
                })).mappings().one_or_none()
                if existing is not None:
                    producer = (await db.execute(text("""
                        SELECT s.job_id, j.run_number
                          FROM v5_document_run_stages s
                          JOIN v5_document_update_jobs j ON j.job_id=s.job_id
                         WHERE s.document_id=:doc AND s.source_version_id=:sv
                           AND s.stage='MARKDOWN' AND s.state='succeeded'
                           AND s.artifact_ids @> CAST(:aid AS jsonb)
                         ORDER BY s.finished_at DESC LIMIT 1
                    """), {
                        "doc": document_id, "sv": source_version_id,
                        "aid": json.dumps([str(existing["markdown_id"])]),
                    })).mappings().one_or_none()
                    return MaterializedMarkdown(
                        existing["markdown_id"], existing["markdown_id_artifact"],
                        existing["pipeline_run_id"], existing["markdown_kind"],
                        reused=True, structure=existing["structure"],
                        reused_from_job_id=producer["job_id"] if producer else None,
                        reused_from_run_number=int(producer["run_number"]) if producer else None,
                    )
            source = await self._load_source(db, document_id, source_version_id)
            if source is None or source["object_state"] != "live":
                raise DocumentWorkerError("SOURCE_VERSION_UNAVAILABLE")

        # The source lookup takes no locks. Verify size and digest outside the
        # transaction, then use the existing publication and lease checks.
        from app.db.bootstrap_runtime import bootstrap_store
        from app.services.infrastructure_clients import active_infrastructure
        from app.services.infrastructure_configuration import operation

        if (
            source["backend"] == "minio"
            and getattr(self.blobs, "managed", False)
            and bootstrap_store().managed
            and active_infrastructure.get() is None
        ):
            async with operation(("minio",)):
                raw = await self.blobs.read_bytes_async(
                    source["backend"],
                    source["object_key"],
                    expected_sha256=bytes(source["sha256"]),
                    expected_size=source["size_bytes"],
                )
        else:
            raw = await self.blobs.read_bytes_async(
                source["backend"],
                source["object_key"],
                expected_sha256=bytes(source["sha256"]),
                expected_size=source["size_bytes"],
            )

        if source["document_extension"] == "md":
            try:
                markdown = raw.decode("utf8")
            except UnicodeDecodeError as exc:
                raise DocumentWorkerError("DIRECT_MARKDOWN_INVALID") from exc
            kind = "direct_md"
        elif source["document_extension"] == "pdf":
            if modern and isinstance(self.pdf_parser, ExistingPdfParser):
                if not parser_key:
                    raise DocumentWorkerError("MINERU_SNAPSHOT_UNAVAILABLE")
                markdown = await self.pdf_parser.parse(raw, source["filename"], expected=parser_key,
                                                       **({"quality": True} if quality else {}))
            else:
                markdown = await self.pdf_parser.parse(raw, source["filename"])
            if isinstance(markdown, tuple):
                markdown, archive = markdown
            if not isinstance(markdown, str):
                raise DocumentWorkerError("PDF_PARSER_CONTRACT_INVALID")
            kind = "mineru"
        else:
            raise DocumentWorkerError("SOURCE_TYPE_UNSUPPORTED")
        if not markdown.strip():
            raise DocumentWorkerError("MARKDOWN_EMPTY")
        if modern:
            try:
                markdown, summary, envelope = await to_thread.run_sync(structure_bundle.prepare, markdown, archive)
            except Exception as exc:
                raise DocumentWorkerError("DOCUMENT_STRUCTURE_FAILED") from exc
            from app.services.parse_bundle import LIMIT
            if len(envelope) > LIMIT:
                raise DocumentWorkerError("PARSE_BUNDLE_TOO_LARGE")

        async with self.factory.begin() as db:
            if not force_rebuild:
                existing = await db.scalar(text("""
                    SELECT m.markdown_id FROM v5_document_markdown_versions m
                      JOIN v5_artifacts a ON a.artifact_id=m.markdown_id AND a.state='verified'
                      JOIN stored_objects o ON (o.object_id,o.generation)=(a.object_id,a.generation) AND o.state='live'
                     WHERE m.document_id=:document AND m.source_version_id=:source
                       AND coalesce(a.snapshot->'compute'->'options'->'structure'->>'version','')=:rule
                       AND coalesce(a.snapshot->'compute'->'options'->>'parser','')=:parser
                       AND (a.snapshot->'compute'->'options'->>'caption_identity') IS NULL
                     ORDER BY m.created_at DESC LIMIT 1
                """), {"document": document_id, "source": source_version_id, "rule": rule, "parser": parser_key})
                if existing:
                    artifact = await db.scalar(text("""
                        SELECT artifact_id FROM v5_artifacts
                         WHERE artifact_id=:markdown
                    """), {"markdown": existing})
                    return MaterializedMarkdown(existing, artifact, None, kind, reused=True)
            service_id, service_epoch = await self._internal_service(db)
            effective_actor = actor_id or source["created_by"]
            actor = await db.scalar(text("""
                SELECT auth_epoch FROM principals
                 WHERE principal_id=:actor AND status='active'
            """), {"actor": effective_actor})
            if actor is None and source["created_by"] != effective_actor:
                effective_actor = source["created_by"]
                actor = await db.scalar(text("""
                    SELECT auth_epoch FROM principals
                     WHERE principal_id=:actor AND status='active'
                """), {"actor": effective_actor})
            if actor is None:
                raise DocumentWorkerError("ACTOR_UNAVAILABLE")
            processing_doc = source["processing_doc_id"]
            generation = await db.scalar(text("""
                SELECT greatest(d.publish_generation,
                       COALESCE((SELECT max(publish_generation) FROM v5_runs
                                  WHERE doc_id=d.kb_document_id),0))+1
                  FROM kb_documents d WHERE d.kb_document_id=:doc
            """), {"doc": processing_doc})
            run_id, stage_id, attempt_id = uuid4(), uuid4(), uuid4()
            namespace = f"{run_id.hex}/{stage_id.hex}/{attempt_id.hex}/1"
            claim = Claim(run_id, stage_id, attempt_id, 1, namespace)
            parse_id, set_id, markdown_id = uuid4(), uuid4(), uuid4()
            parse_node = version_repo.Node(
                parse_id, version_repo.compute("parse", []), envelope, None, None,
            )
            if modern:
                parse_node.spec.update(
                    implementation="document-parse/2",
                    source={"sha256": bytes(source["sha256"]).hex(),
                            "source_version_id": str(source_version_id), "content_id": str(source["content_id"])},
                    options={"structure_version": rule, "kind": kind, "parser": parser_key,
                             "archive_sha256": sha256(archive).hexdigest() if archive else None})
            parse_edge = [
                "parse", str(parse_id), sha256(parse_node.data).hexdigest(),
            ]
            set_node = version_repo.Node(
                set_id,
                version_repo.compute("set", [parse_edge]), b"[]", None, None,
            )
            set_edge = [
                "set", str(set_id), sha256(set_node.data).hexdigest(),
            ]
            markdown_spec = version_repo.compute(
                "markdown",
                [parse_edge, set_edge],
            )
            if modern:
                markdown_spec.update(implementation=rule, options={"structure": summary, "parser": parser_key})
            markdown_node = version_repo.Node(
                markdown_id, markdown_spec, markdown.encode("utf8"), None, None,
            )
            req_key = f"s78-md:{source_version_id}:{run_id.hex[:12]}" if force_rebuild else f"s78-md:{source_version_id}"
            if modern:
                req_key = self._key("parse", req_key, rule, parser_key)
            await db.execute(text("""
                INSERT INTO v5_runs(
                    run_id,doc_id,actor_id,content_id,request_key,request_digest,
                    target,mode,snapshot,publish_generation,publish_eligible,
                    run_state,service_id,service_epoch,actor_epoch,delegated_action,
                    completed_mask,source_version_id
                ) SELECT
                    :run,:doc,:actor,d.content_id,:key,:digest,3,
                    'advance',CAST(:snapshot AS jsonb),:generation,false,'running',
                    :service,:service_epoch,:actor_epoch,'process',3,:source
                  FROM kb_documents d WHERE d.kb_document_id=:doc
            """), {
                "run": run_id, "doc": processing_doc, "actor": effective_actor,
                "key": req_key, "digest": sha256(req_key.encode()).digest(),
                "snapshot": json.dumps({"markdown_kind": kind}),
                "generation": generation, "service": service_id,
                "service_epoch": service_epoch, "actor_epoch": actor,
                "source": source_version_id,
            })
            await db.execute(text("""
                INSERT INTO v5_stages(
                    stage_id,doc_id,run_id,step,partition,fp,due,priority,
                    state,attempt_count,fencing_token
                ) VALUES(
                    :stage,:doc,:run,'parse','root',:digest,clock_timestamp(),0,
                    'waiting',0,0
                )
            """), {
                "stage": stage_id, "doc": processing_doc, "run": run_id,
                "digest": sha256(markdown.encode("utf8")).digest(),
            })
            await db.execute(text("""
                INSERT INTO v5_attempts(
                    attempt_id,run_id,stage_id,worker_id,instance_id,fencing_token,
                    namespace,heartbeat,lease_expires_at,state,progress,
                    publication_digest
                ) VALUES(
                    :attempt,:run,:stage,:service,:instance,1,:namespace,
                    clock_timestamp(),clock_timestamp()+interval '5 minutes',
                    'succeeded',100,:digest
                )
            """), {
                "attempt": attempt_id, "run": run_id, "stage": stage_id,
                "service": service_id, "instance": uuid4(), "namespace": namespace,
                "digest": sha256(markdown.encode("utf8")).digest(),
            })
            await db.execute(text("""
                UPDATE v5_stages SET current_attempt_id=:attempt,
                    state='running',attempt_count=1,fencing_token=1
                 WHERE stage_id=:stage
            """), {"attempt": attempt_id, "stage": stage_id})

            registered = []
            for node in (parse_node, set_node, markdown_node):
                object_id = uuid4()
                storage_generation = await db.scalar(text(
                    "SELECT nextval('storage_generation')"
                ))
                key = (
                    f"{namespace}/{object_id.hex}.{storage_generation}.zip"
                )
                await db.execute(text("""
                    INSERT INTO stored_objects(
                        object_id,generation,backend,object_key,object_version,
                        checksum,size,state,attempt_id,rev
                    ) VALUES(
                        :object,:generation,'local',:key,:version,:sha,:size,
                        'staged',:attempt,0
                    )
                """), {
                    "object": object_id, "generation": storage_generation,
                    "key": key, "version": str(storage_generation),
                    "sha": sha256(node.data).digest(), "size": len(node.data),
                    "attempt": attempt_id,
                })
                await to_thread.run_sync(
                    Bundles(self.originals).seal, key, node.data,
                )
                obj = (await db.execute(text("""
                    SELECT * FROM stored_objects WHERE object_id=:object
                """), {"object": object_id})).one()
                await version_repo.register(
                    db, claim, processing_doc,
                    version_repo.Node(node.id, node.spec, node.data, obj, None),
                )
                registered.append((node, object_id, storage_generation))
            for node, _, _ in registered:
                await db.execute(text("""
                    INSERT INTO v5_stage_artifacts(
                        doc_id,stage_id,direction,slot,artifact_id
                    ) VALUES(:doc,:stage,'output',:slot,:artifact)
                """), {
                    "doc": processing_doc, "stage": stage_id,
                    "slot": node.slot, "artifact": node.id,
                })
            await db.execute(text("""
                UPDATE v5_versions SET state='history'
                 WHERE doc_id=:doc AND state='published'
            """), {"doc": processing_doc})
            version_id = uuid4()
            await db.execute(text("""
                INSERT INTO v5_versions(
                    version_id,doc_id,run_id,publish_generation,milestone,
                    parse_id,markdown_id,state
                ) VALUES(
                    :version,:doc,:run,:generation,2,:parse,:markdown,'published'
                )
            """), {
                "version": version_id, "doc": processing_doc, "run": run_id,
                "generation": generation, "parse": parse_id,
                "markdown": markdown_id,
            })
            for _, object_id, storage_generation in registered:
                await db.execute(text("""
                    INSERT INTO pins(
                        pin_id,version_id,object_id,generation,purpose
                    ) VALUES(
                        :pin,:version,:object,:generation,'publication'
                    )
                """), {
                    "pin": uuid4(), "version": version_id,
                    "object": object_id, "generation": storage_generation,
                })
            await db.execute(text("""
                UPDATE kb_documents
                   SET display_version_id=:version,target_run_id=NULL,
                       publish_generation=:generation,rev=rev+1
                 WHERE kb_document_id=:doc
            """), {
                "version": version_id, "generation": generation,
                "doc": processing_doc,
            })
            await db.execute(text("""
                INSERT INTO v5_document_markdown_versions(
                    document_id,source_version_id,markdown_id,pipeline_run_id,
                    markdown_kind,created_at
                ) VALUES(
                    :document,:source,:markdown,:run,:kind,clock_timestamp()
                )
            """), {
                "document": document_id, "source": source_version_id,
                "markdown": markdown_id, "run": run_id, "kind": kind,
            })
            await db.execute(text("""
                UPDATE v5_stages
                   SET state='succeeded',current_attempt_id=NULL,
                       winner_id=:attempt,rev=rev+1
                 WHERE stage_id=:stage
            """), {"attempt": attempt_id, "stage": stage_id})
            await db.execute(text("""
                UPDATE v5_runs
                   SET run_state='succeeded',completed_mask=3,
                       publish_eligible=false,rev=rev+1
                 WHERE run_id=:run
            """), {"run": run_id})
            return MaterializedMarkdown(
                markdown_id, markdown_id, run_id, kind, structure=summary,
            )

    @staticmethod
    def _key(prefix: str, *parts: object) -> str:
        digest = sha256(
            json.dumps([prefix, *(str(item) for item in parts)],
                       separators=(",", ":")).encode()
        ).hexdigest()
        return f"{prefix}:{digest}"[:128]

    async def _job_context(self, job) -> dict:
        async with self.factory.begin() as db:
            row = (await db.execute(text("""
                SELECT v.*,d.kb_id AS anchor_kb_id,d.kb_document_id,
                       d.display_version_id,d.publish_generation,
                       k.binding_rev,k.config_rev,k.state AS kb_state,
                       p.auth_epoch,p.status AS principal_status,
                       j.requested_by AS requested_by,
                       e.details AS entry_details
                  FROM v5_document_update_jobs j
                  JOIN v5_document_processing_entries e ON e.entry_id=j.entry_id
                  JOIN v5_documents v ON v.document_id=j.document_id
                  JOIN kb_documents d ON d.kb_document_id=v.processing_doc_id
                  JOIN v5_knowledge_bases k ON k.kb_id=d.kb_id
                  JOIN principals p ON p.principal_id=j.requested_by
                 WHERE j.job_id=:job
            """), {"job": job["job_id"]})).mappings().one_or_none()
            if not row:
                raise DocumentWorkerError("JOB_DOCUMENT_UNAVAILABLE")
            if row["state"] != "active" or row["principal_status"] != "active":
                raise DocumentWorkerError("JOB_DOCUMENT_UNAVAILABLE")
            if row["current_source_version_id"] != job["source_version_id"]:
                raise DocumentWorkerError("SOURCE_SUPERSEDED")
            if row["kb_state"] != "active":
                raise DocumentWorkerError("ANCHOR_KB_UNAVAILABLE")
            return dict(row)

    async def _input_rows(self, job, build_id):
        """Authorize the entire ordered build before any external request."""
        async with self.factory.begin() as db:
            rows = (await db.execute(text("""
                SELECT c.chunk_id,c.build_id,c.seq,c.text,c.sha,c.metadata AS metadata_json,b.count
                  FROM v5_document_update_jobs j
                  JOIN v5_documents d ON d.document_id=j.document_id AND d.state='active'
                  JOIN v5_document_markdown_versions mv ON mv.document_id=j.document_id
                       AND mv.source_version_id=j.source_version_id
                  JOIN v5_chunk_builds b ON b.markdown_id=mv.markdown_id AND b.doc_id=d.processing_doc_id
                  JOIN v5_artifacts a ON a.artifact_id=b.build_id AND a.doc_id=b.doc_id AND a.state='verified'
                  JOIN v5_chunks c ON c.build_id=b.build_id
                 WHERE j.job_id=:job AND j.state='running' AND b.build_id=:build ORDER BY c.seq
            """), {"job": job["job_id"], "build": build_id})).all()
        if not rows or len(rows) != rows[0].count or any(i != row.seq for i, row in enumerate(rows)):
            raise DocumentWorkerError("PROVIDER_INPUT_COUNT_UNSUPPORTED")
        return rows

    async def _provider_batch(
        self, job, build_id: UUID, embedding: EmbeddingComputation,
    ):
        """Resolve one user-triggered Preview provider call or explicit checkpoint."""
        if (self.provider_batch is not None
                or self.provider_checkpoint_sha256 is not None):
            if (self.provider_batch is None
                    or self.provider_checkpoint_sha256 is None):
                raise DocumentWorkerError(
                    "EMBEDDING_STAGE_UNAVAILABLE",
                    "provider batch and checkpoint digest must be supplied together",
                )
            return self.provider_batch, self.provider_checkpoint_sha256
        if (type(embedding.dimension) is not int
                or embedding.dimension not in provider_contract.SUPPORTED_DIMENSIONS):
            raise DocumentWorkerError(
                "EMBEDDING_DIMENSION_UNSUPPORTED",
                f"provider embedding dimension {embedding.dimension!r} is not supported by {provider_contract.MODEL}",
            )
        rows = await self._input_rows(job, build_id)
        projection = job.get("projection", retrieval_text.VERSION)
        from app.services.projection_budget import BudgetExceeded
        try:
            texts = retrieval_text.inputs(rows, projection)
        except BudgetExceeded as error:
            raise DocumentWorkerError("EMBEDDING_INPUT_INVALID_OR_TOO_LARGE", str(error)) from error
        except ValueError as error:
            if str(error) == "invalid retrieval input budget":
                raise DocumentWorkerError("EMBEDDING_INPUT_INVALID_OR_TOO_LARGE") from None
            raise
        # Check the complete projection before the first paid request.
        if not all(provider_contract.input_size_allowed(value) for value in texts):
            raise DocumentWorkerError("EMBEDDING_INPUT_INVALID_OR_TOO_LARGE")
        try:
            runtime = await embedding_execution(embedding)
        except ConfigurationError as error:
            raise DocumentWorkerError(str(error)) from None
        input_hash = provider_input_sha256(texts)
        checkpoint_key = sha256(json.dumps([
            "s78-provider-checkpoint/1" if projection == retrieval_text.LEGACY else [
                "s78-provider-checkpoint/2", projection, retrieval_text.parameters(projection),
                embedding.dimension, embedding.revision, embedding.metric, embedding.target_space,
                (embedding.extra_options or {}).get("registry_model_id"),
            ],
            str(job["job_id"]),
            str(build_id),
            embedding.identity,
            input_hash,
        ], separators=(",", ":")).encode("utf-8")).hexdigest()
        checkpoint_path = (
            Path(get_settings().DATA_DIR)
            / "state"
            / "provider-checkpoints"
            / f"{checkpoint_key}.json"
        )
        if checkpoint_path.is_file():
            try:
                saved = provider_checkpoint.load(checkpoint_path)
            except EmbeddingProviderError as exc:
                raise DocumentWorkerError(
                    "PROVIDER_CHECKPOINT_INVALID", exc.code,
                ) from None
            if (saved.batch.input_sha256 != input_hash
                    or saved.batch.dimension != embedding.dimension
                    or saved.batch.provider != provider_contract.PROVIDER
                    or saved.batch.returned_model != provider_contract.MODEL):
                raise DocumentWorkerError("PROVIDER_CHECKPOINT_INVALID")
            return saved.batch, saved.sha256
        try:
            configured_batch_size = int(
                getattr(get_settings(), "CDP_EMBEDDING_BATCH_SIZE", MAX_REQUEST_INPUTS)
                or MAX_REQUEST_INPUTS
            )
            from app.services.model_calls import call_context
            with call_context(purpose="embedding_build",
                              model_id=(embedding.extra_options or {}).get("registry_model_id")):
                batch = await embed_many(
                    texts,
                    api_key=runtime.key.get_secret_value(),
                    transport=runtime.transport(),
                    endpoint=provider_contract.ENDPOINT,
                    model=provider_contract.MODEL,
                    dimension=embedding.dimension,
                    timeout=runtime.timeout,
                    batch_size=max(1, min(MAX_REQUEST_INPUTS, configured_batch_size)),
                )
        except EmbeddingProviderError as exc:
            raise DocumentWorkerError(
                "PROVIDER_EXECUTION_FAILED", exc.code,
            ) from None
        except ValueError:
            raise DocumentWorkerError("PROVIDER_CONFIGURATION_INVALID") from None
        try:
            saved = provider_checkpoint.save(checkpoint_path, batch)
        except FileExistsError:
            saved = provider_checkpoint.load(checkpoint_path)
        return saved.batch, saved.sha256

    async def _check_cancelled(self, job_id: UUID) -> None:
        async with self.factory.begin() as db:
            cancelled = await db.scalar(text("""
                SELECT cancellation_requested_at IS NOT NULL OR state='cancelled'
                  FROM v5_document_update_jobs WHERE job_id=:job
            """), {"job": job_id})
            if cancelled:
                raise _JobCancelled()

    async def _ensure_stages_initialized(self, job) -> None:
        from app.services.task_center import initialize_run_stages
        target = DocumentStage(job.get("target_stage") or "PUBLISHED")
        async with self.factory.begin() as db:
            await initialize_run_stages(
                db,
                job_id=job["job_id"],
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                target_stage=target,
            )

    async def _get_stage_row(self, job_id: UUID, stage: str) -> dict | None:
        async with self.factory.begin() as db:
            row = (await db.execute(text("""
                SELECT * FROM v5_document_run_stages
                 WHERE job_id=:job AND stage=:stage
            """), {"job": job_id, "stage": stage})).mappings().one_or_none()
            return dict(row) if row else None

    async def _begin_stage_attempt(
        self, job, stage: str, *, service_id: UUID, token: UUID,
    ) -> tuple[UUID, UUID, int, datetime]:
        now = datetime.now(timezone.utc)
        async with self.factory.begin() as db:
            if stage == "DOCUMENT_AI":
                await self._check_ai_lease(db, job)
                # Reclaiming the worker lease does not authorize a second send.
                # Retain the interrupted attempt and let the service reconcile it.
                await db.execute(text("""
                    UPDATE v5_document_run_attempts
                       SET state='lost', finished_at=clock_timestamp(), error_code='LEASE_LOST'
                     WHERE job_id=:job AND stage='DOCUMENT_AI' AND state='running'
                """), {"job": job["job_id"]})
                await db.execute(text("""
                    UPDATE v5_document_processing_entries
                       SET state='running', updated_at=clock_timestamp()
                     WHERE entry_id=:entry
                """), {"entry": job["entry_id"]})
            srow = (await db.execute(text("""
                SELECT stage_row_id, attempt_count FROM v5_document_run_stages
                 WHERE job_id=:job AND stage=:stage FOR UPDATE
            """), {"job": job["job_id"], "stage": stage})).mappings().one()
            attempt_number = int(srow["attempt_count"] or 0) + 1
            attempt_id = uuid4()
            await db.execute(text("""
                UPDATE v5_document_run_stages
                   SET state='running', attempt_count=:num,
                       started_at=COALESCE(started_at, :now),
                       finished_at=NULL, duration_ms=NULL,
                       error_code=NULL, error_message=NULL,
                       updated_at=clock_timestamp()
                 WHERE stage_row_id=:srow
            """), {"num": attempt_number, "now": now, "srow": srow["stage_row_id"]})
            await db.execute(text("""
                INSERT INTO v5_document_run_attempts(
                    attempt_row_id, job_id, stage_row_id, document_id, source_version_id,
                    stage, attempt_number, state, worker_id, lease_token,
                    reused, artifact_ids, started_at, detail
                ) VALUES (
                    :aid, :job, :srow, :doc, :sv, :stage, :num, 'running',
                    :worker, :token, false, '[]'::jsonb, :now, '{}'::jsonb
                )
            """), {
                "aid": attempt_id, "job": job["job_id"], "srow": srow["stage_row_id"],
                "doc": job["document_id"], "sv": job["source_version_id"],
                "stage": stage, "num": attempt_number, "worker": service_id,
                "token": token, "now": now,
            })
            await self._sync_stage_summary(db, job["job_id"])
            await record_processing_event(
                db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=job["job_id"],
                run_number=int(job.get("run_number") or 1),
                stage=stage,
                attempt_number=attempt_number,
                event_type="stage.started",
                state="running",
                actor_id=job["requested_by"],
                executor_type="worker",
                detail={"attempt_number": attempt_number},
            )
            return srow["stage_row_id"], attempt_id, attempt_number, now

    async def _complete_stage_attempt(
        self, job, stage: str, stage_row_id: UUID, attempt_id: UUID,
        attempt_number: int, started_at: datetime, *,
        reused: bool, artifact_ids: list[str],
        reused_from_job_id: UUID | None = None,
        reused_from_run_number: int | None = None,
        detail: dict | None = None, db=None,
    ) -> None:
        finished_at = datetime.now(timezone.utc)
        duration_ms = max(0, int(round((finished_at - started_at).total_seconds() * 1000.0)))
        final_state = "reused" if reused else "succeeded"
        aids_json = json.dumps(artifact_ids, separators=(",", ":"))
        detail_json = json.dumps(detail or {}, ensure_ascii=False, separators=(",", ":"))
        async with (self.factory.begin() if db is None else nullcontext(db)) as db:
            await db.execute(text("""
                UPDATE v5_document_run_stages
                   SET state=:state, reused=:reused,
                       reused_from_job_id=:rf_job, reused_from_run_number=:rf_num,
                       artifact_ids=CAST(:aids AS jsonb),
                       finished_at=:fin, duration_ms=:dur,
                       detail=CAST(:detail AS jsonb),
                       updated_at=clock_timestamp()
                 WHERE stage_row_id=:srow
            """), {
                "state": final_state, "reused": reused,
                "rf_job": reused_from_job_id, "rf_num": reused_from_run_number,
                "aids": aids_json, "fin": finished_at, "dur": duration_ms,
                "detail": detail_json, "srow": stage_row_id,
            })
            await db.execute(text("""
                UPDATE v5_document_run_attempts
                   SET state=:state, reused=:reused,
                       reused_from_job_id=:rf_job,
                       artifact_ids=CAST(:aids AS jsonb),
                       finished_at=:fin, duration_ms=:dur,
                       detail=CAST(:detail AS jsonb)
                 WHERE attempt_row_id=:aid
            """), {
                "state": final_state, "reused": reused,
                "rf_job": reused_from_job_id, "aids": aids_json,
                "fin": finished_at, "dur": duration_ms,
                "detail": detail_json, "aid": attempt_id,
            })
            await self._sync_stage_summary(db, job["job_id"])
            ev_detail = dict(detail or {})
            ev_detail["artifact_count"] = len(artifact_ids)
            if reused:
                ev_detail["reused"] = True
                if reused_from_run_number is not None:
                    ev_detail["reused_from_run_number"] = reused_from_run_number
            await record_processing_event(
                db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=job["job_id"],
                run_number=int(job.get("run_number") or 1),
                stage=stage,
                attempt_number=attempt_number,
                event_type="stage.reused" if reused else "stage.succeeded",
                state=final_state,
                actor_id=job["requested_by"],
                executor_type="worker",
                duration_ms=duration_ms,
                detail=ev_detail,
            )

    async def _fail_stage_attempt(
        self, job, stage: str, stage_row_id: UUID, attempt_id: UUID,
        attempt_number: int, started_at: datetime, error: Exception,
        *, detail: dict | None = None, db=None,
    ) -> None:
        finished_at = datetime.now(timezone.utc)
        duration_ms = max(0, int(round((finished_at - started_at).total_seconds() * 1000.0)))
        code = error.code if isinstance(error, DocumentWorkerError) else type(error).__name__
        message = str(error)[:2000]
        detail_json = json.dumps(detail or {}, ensure_ascii=False, separators=(",", ":"))
        async with (self.factory.begin() if db is None else nullcontext(db)) as db:
            await db.execute(text("""
                UPDATE v5_document_run_stages
                   SET state='failed', error_code=:code, error_message=:msg,
                       detail=detail || CAST(:detail AS jsonb),
                       finished_at=:fin, duration_ms=:dur,
                       updated_at=clock_timestamp()
                 WHERE stage_row_id=:srow
            """), {
                "code": code, "msg": message, "fin": finished_at,
                "dur": duration_ms, "srow": stage_row_id,
                "detail": detail_json,
            })
            await db.execute(text("""
                UPDATE v5_document_run_attempts
                   SET state='failed', error_code=:code, error_message=:msg,
                       finished_at=:fin, duration_ms=:dur
                 WHERE attempt_row_id=:aid
            """), {"code": code, "msg": message, "fin": finished_at, "dur": duration_ms, "aid": attempt_id})
            await self._sync_stage_summary(db, job["job_id"])
            await record_processing_event(
                db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=job["job_id"],
                run_number=int(job.get("run_number") or 1),
                stage=stage,
                attempt_number=attempt_number,
                event_type="stage.failed",
                state="failed",
                actor_id=job["requested_by"],
                executor_type="worker",
                duration_ms=duration_ms,
                error_code=code,
                error_message=message,
                detail={"attempt_number": attempt_number, **(detail or {})},
            )

    @staticmethod
    async def _sync_stage_summary(db, job_id: UUID) -> None:
        rows = (await db.execute(text("""
            SELECT stage, state FROM v5_document_run_stages WHERE job_id=:job
        """), {"job": job_id})).all()
        summary = {stage: state for stage, state in rows}
        await db.execute(text("""
            UPDATE v5_document_update_jobs
               SET stage_summary=CAST(:summary AS jsonb)
             WHERE job_id=:job
        """), {"summary": json.dumps(summary, separators=(",", ":")), "job": job_id})

    async def _check_actor_process_permission(self, actor_id: UUID, document_id: UUID) -> bool:
        """Re-verify real-time V5 document management ACL before running any stage."""
        from app.models.document_management import DocumentKBLink
        from app.models.knowledge import KnowledgeBase

        async with self.factory.begin() as db:
            policy = ResourcePredicates(actor_id)
            if bool(await db.scalar(select(policy.is_super_admin()))):
                return True
            confidential = await db.scalar(text("""
                SELECT confidential FROM v5_documents WHERE document_id=:doc AND state='active'
            """), {"doc": document_id})
            if confidential is None:
                return False
            if confidential and not bool(await db.scalar(select(policy.can_read_confidential()))):
                return False
            manageable_kbs = select(KnowledgeBase.kb_id).where(
                policy.library("add"),
                ~KnowledgeBase.settings.has_key("internal_kind"),
            )
            return bool(await db.scalar(
                select(func.count()).select_from(DocumentKBLink).where(
                    DocumentKBLink.document_id == document_id,
                    DocumentKBLink.state == "active",
                    DocumentKBLink.kb_id.in_(manageable_kbs),
                )
            ))

    async def _resolve_dense_anchor_actor(self, requested_by: UUID, processing_doc_id: UUID) -> UUID:
        """Resolve an internal principal that can access the hidden anchor kb_document for DenseBuild.

        Only called AFTER _check_actor_process_permission(requested_by, document_id) has succeeded.
        Audit logs and v5_document_processing_events always record requested_by.
        """
        from app.models.knowledge import KBDocument

        async with self.factory.begin() as db:
            can_direct = await db.scalar(
                select(KBDocument.kb_document_id).where(
                    KBDocument.kb_document_id == processing_doc_id,
                    ResourcePredicates(requested_by).document("process", "reuse"),
                )
            )
            if can_direct is not None:
                return requested_by
            sa_pid = await db.scalar(text("""
                SELECT u.user_id
                  FROM user_accounts u
                  JOIN principals p ON p.principal_id=u.user_id
                 WHERE u.role='SUPER_ADMIN' AND upper(u.status)='ACTIVE' AND p.status='active'
                 ORDER BY u.created_at ASC LIMIT 1
            """))
            return sa_pid or requested_by

    async def _check_actor_publish_permission(self, actor_id: UUID, document_id: UUID) -> bool:
        """Re-verify §4.4 multi-KB publish permission against current ACL state."""
        from app.models.document_management import DocumentKBLink
        from app.models.knowledge import KnowledgeBase

        async with self.factory.begin() as db:
            policy = ResourcePredicates(actor_id)
            if bool(await db.scalar(select(policy.is_super_admin()))):
                return True
            confidential = await db.scalar(text("""
                SELECT confidential FROM v5_documents WHERE document_id=:doc AND state='active'
            """), {"doc": document_id})
            if confidential is None:
                return False
            if confidential and not bool(await db.scalar(select(policy.can_read_confidential()))):
                return False
            manageable_kbs = select(KnowledgeBase.kb_id).where(
                policy.library("add"),
                ~KnowledgeBase.settings.has_key("internal_kind"),
            )
            active = (
                DocumentKBLink.document_id == document_id,
                DocumentKBLink.state == "active",
            )
            total = int(await db.scalar(select(func.count()).select_from(DocumentKBLink).where(*active)) or 0)
            if total == 0:
                return False
            managed = int(await db.scalar(
                select(func.count()).select_from(DocumentKBLink).where(*active, DocumentKBLink.kb_id.in_(manageable_kbs))
            ) or 0)
            return managed == total

    async def _chunk_producer(self, document_id, source_version_id, build_id):
        async with self.factory.begin() as db:
            producer = (await db.execute(text("""
                SELECT s.job_id, j.run_number
                  FROM v5_document_run_stages s
                  JOIN v5_document_update_jobs j ON j.job_id=s.job_id
                 WHERE s.document_id=:doc AND s.source_version_id=:sv
                   AND s.stage='CHUNK' AND s.state='succeeded'
                   AND s.artifact_ids @> CAST(:aid AS jsonb)
                 ORDER BY s.finished_at DESC LIMIT 1
            """), {
                "doc": document_id, "sv": source_version_id,
                "aid": json.dumps([str(build_id)]),
            })).mappings().one_or_none()
            return producer

    async def _find_reusable_sealed_dense(
        self, processing_doc_id: UUID, build_id: UUID, embedding_id: UUID,
    ) -> UUID | None:
        async with self.factory.begin() as db:
            return await db.scalar(text("""
                SELECT o.object_id
                  FROM v5_artifacts a
                  JOIN stored_objects o ON o.object_id=a.object_id AND o.generation=a.generation
                 WHERE a.doc_id=:doc AND a.kind='dense' AND a.state='verified'
                   AND o.state='live'
                   AND a.snapshot->'compute'->>'build_id'=:build
                   AND a.snapshot->'compute'->>'embedding_id'=:emb
                 ORDER BY a.verified_at DESC LIMIT 1
            """), {"doc": processing_doc_id, "build": str(build_id), "emb": str(embedding_id)})

    async def _update_refresh_entry(self, job, updater) -> None:
        """Update entry.details.refresh while preserving the frozen run snapshot."""
        async with self.factory.begin() as db:
            row = (await db.execute(text("""
                SELECT details FROM v5_document_processing_entries
                 WHERE entry_id=:entry FOR UPDATE
            """), {"entry": job["entry_id"]})).mappings().one_or_none()
            if row is None:
                raise DocumentWorkerError("REFRESH_ENTRY_MISSING")
            details = dict(row["details"] or {})
            refresh = dict(details.get("refresh") or {})
            updater(refresh)
            refresh["updated_at"] = datetime.now(timezone.utc).isoformat()
            details["refresh"] = refresh
            await db.execute(text("""
                UPDATE v5_document_processing_entries
                   SET details=CAST(:details AS jsonb),
                       updated_at=clock_timestamp()
                 WHERE entry_id=:entry
            """), {
                "details": json.dumps(
                    details, ensure_ascii=False, separators=(",", ":"), default=str,
                ),
                "entry": job["entry_id"],
            })

    async def _set_refresh_build_states(
        self, job, build_states: list[dict],
    ) -> None:
        def apply(refresh: dict) -> None:
            refreshed = []
            for item in build_states:
                refreshed.append({
                    "build_id": str(item["build_id"]),
                    "build_code": item.get("build_code"),
                    "label": item.get("label") or "",
                    "strategy_id": item.get("strategy_id"),
                    "strategy_revision": item.get("strategy_revision"),
                    "chunk_count": int(item.get("chunk_count") or 0),
                    "state": item.get("state") or "pending",
                    "embedding_id": (
                        str(item["embedding_id"])
                        if item.get("embedding_id") else None
                    ),
                    "stored_object_id": (
                        str(item["stored_object_id"])
                        if item.get("stored_object_id") else None
                    ),
                    "message": item.get("message"),
                })
            refresh["builds"] = refreshed
            refresh["total_builds"] = len(refreshed)
            refresh["pending_builds"] = sum(
                1 for item in refreshed
                if item["state"] not in ("ready", "milvus_ready", "completed")
            )
            refresh["completed_builds"] = sum(
                1 for item in refreshed
                if item["state"] in ("ready", "milvus_ready", "completed")
            )
            refresh["reused_builds"] = sum(
                1 for item in build_states if item.get("reused")
            )
        await self._update_refresh_entry(job, apply)

    async def _update_refresh_stage_detail(
        self, job_id: UUID, stage: str, detail: dict,
    ) -> None:
        async with self.factory.begin() as db:
            await db.execute(text("""
                UPDATE v5_document_run_stages
                   SET detail=CAST(:detail AS jsonb),
                       updated_at=clock_timestamp()
                 WHERE job_id=:job AND stage=:stage
            """), {
                "detail": json.dumps(
                    detail, ensure_ascii=False, separators=(",", ":"), default=str,
                ),
                "job": job_id,
                "stage": stage,
            })

    async def _refresh_event(
        self,
        job,
        *,
        event_type: str,
        state: str,
        stage: str,
        detail: dict,
        attempt_number: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self.factory.begin() as db:
            await record_processing_event(
                db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=job["job_id"],
                run_number=int(job.get("run_number") or 1),
                stage=stage,
                attempt_number=attempt_number,
                event_type=event_type,
                state=state,
                actor_id=job["requested_by"],
                executor_type="worker",
                error_code=error_code,
                error_message=error_message,
                detail=detail,
            )

    async def _refresh_actor_context(self, job, context) -> tuple[UUID, PrincipalContext]:
        exec_actor_id = await self._resolve_dense_anchor_actor(
            job["requested_by"], context["processing_doc_id"],
        )
        async with self.factory.begin() as db:
            epoch = await db.scalar(text("""
                SELECT auth_epoch FROM principals WHERE principal_id=:pid
            """), {"pid": exec_actor_id})
        return exec_actor_id, PrincipalContext(exec_actor_id, int(epoch or 0))

    async def _validate_refresh_builds(
        self, job, context, refresh: dict,
    ) -> list[dict]:
        raw = refresh.get("builds")
        if not isinstance(raw, list) or not raw:
            raise DocumentWorkerError("REFRESH_BUILD_SNAPSHOT_EMPTY")
        ids: list[UUID] = []
        normalized: list[dict] = []
        for item in raw:
            try:
                build_id = UUID(str(item["build_id"]))
            except (KeyError, ValueError, TypeError):
                raise DocumentWorkerError("REFRESH_BUILD_SNAPSHOT_INVALID") from None
            ids.append(build_id)
            state = str(item.get("state") or "pending")
            normalized.append({
                "build_id": build_id,
                "build_code": item.get("build_code"),
                "label": item.get("label") or "",
                "strategy_id": item.get("strategy_id"),
                "strategy_revision": item.get("strategy_revision"),
                "chunk_count": int(item.get("chunk_count") or 0),
                "state": "ready" if state == "ready" else "pending",
                "embedding_id": (
                    UUID(str(item["embedding_id"]))
                    if item.get("embedding_id") else None
                ),
                "stored_object_id": (
                    UUID(str(item["stored_object_id"]))
                    if item.get("stored_object_id") else None
                ),
                "reused": state == "ready",
                "message": None,
            })
        from app.services.document_lineage import effective_builds
        async with self.factory() as db:
            builds = await effective_builds(
                db, document_id=job["document_id"], processing_doc_id=context["processing_doc_id"],
                source_version_id=job["source_version_id"],
            )
        valid = {item.build_id: item for item in builds if item.build_id in ids}
        if len(valid) != len(ids):
            raise DocumentWorkerError(
                "REFRESH_BUILD_SNAPSHOT_INVALID",
                "refresh snapshot contains a build outside the current SourceVersion",
            )
        for item in normalized:
            build = valid[item["build_id"]]
            if (item["strategy_id"] != build.strategy_id or item["strategy_revision"] != build.strategy_revision
                    or item["chunk_count"] != build.chunk_count):
                raise DocumentWorkerError("REFRESH_BUILD_SNAPSHOT_INVALID")
            item["projection"] = retrieval_text.BUDGET
        return normalized

    @staticmethod
    def _refresh_profile(context, refresh: dict) -> tuple[EmbeddingComputation, EmbeddingProfile]:
        details = context.get("entry_details")
        snapshot = details.get("embedding_snapshot") if isinstance(details, dict) else None
        if not isinstance(snapshot, list) or len(snapshot) != 1 or not isinstance(snapshot[0], dict):
            raise DocumentWorkerError("REFRESH_PROFILE_SNAPSHOT_MISSING")
        try:
            embedding = EmbeddingComputation(**snapshot[0])
        except TypeError:
            raise DocumentWorkerError("REFRESH_PROFILE_SNAPSHOT_INVALID") from None
        profile = profile_from_computation(embedding)
        target_key = str(refresh.get("target_profile_key") or "")
        if profile is None or profile.key != target_key:
            raise DocumentWorkerError("REFRESH_PROFILE_SNAPSHOT_MISMATCH")
        return embedding, profile

    async def _embedding_stage_refresh(
        self,
        job,
        context,
        *,
        service_id: UUID,
        token: UUID,
        embedding: EmbeddingComputation,
        profile: EmbeddingProfile,
        build_states: list[dict],
    ) -> list[dict]:
        emb_stage = await self._get_stage_row(job["job_id"], "EMBEDDING")
        if emb_stage and emb_stage["state"] in ("succeeded", "reused"):
            raw = (emb_stage.get("detail") or {}).get("embeddings")
            if isinstance(raw, list) and raw:
                return raw

        srow_id, att_id, att_num, started = await self._begin_stage_attempt(
            job, "EMBEDDING", service_id=service_id, token=token,
        )
        exec_actor_id, actor = await self._refresh_actor_context(job, context)
        results: list[dict] = []
        errors: dict[str, str] = {}
        reused_all = True
        try:
            frozen_job = job
            for build in build_states:
                job = {**frozen_job, "projection": build.get("projection", frozen_job["projection"])}
                await self._check_cancelled(job["job_id"])
                await self._heartbeat(job["job_id"], token)
                build_id = build["build_id"]
                await self._refresh_event(
                    job,
                    event_type="embedding_refresh.build.started",
                    state="running",
                    stage="EMBEDDING",
                    attempt_number=att_num,
                    detail={
                        "build_code": build.get("build_code"),
                        "build_label": build.get("label"),
                        "strategy_id": build.get("strategy_id"),
                        "profile_key": profile.key,
                    },
                )
                try:
                    async with self.factory() as db:
                        existing = await embeddings_for_profile(
                            db,
                            processing_doc_id=context["processing_doc_id"],
                            build_id=build_id,
                            profile=profile,
                        )
                    existing = [
                        item for item in existing
                        if retrieval_text.version_of(item.snapshot) == job["projection"]
                    ]
                    if existing and job["projection"] != retrieval_text.LEGACY:
                        rows = await self._input_rows(job, build_id)
                        expected = [
                            dict(seq=r.seq, chunk_id=str(r.chunk_id), sha256=bytes(r.sha).hex(),
                                 input_sha256=retrieval_text.digest(value))
                            for r, value in zip(rows, retrieval_text.inputs(rows, job["projection"]), strict=True)
                        ]
                        existing = [item for item in existing
                                    if item.snapshot["compute"]["source"]["ordered_chunk_identity"] == expected]
                    if existing and not job.get("force_rebuild"):
                        emb_id = existing[0].embedding_id
                        reused = True
                        await self._refresh_event(
                            job,
                            event_type="embedding.reused",
                            state="reused",
                            stage="EMBEDDING",
                            attempt_number=att_num,
                            detail={
                                "build_code": build.get("build_code"),
                                "embedding_id": str(emb_id),
                                "profile_key": profile.key,
                            },
                        )
                    else:
                        if embedding.provider == "cdp.local.mock":
                            if embedding.identity != "mock:sha256:1":
                                raise DocumentWorkerError("EMBEDDING_IDENTITY_UNSUPPORTED")
                            space = Space(
                                embedding.dimension,
                                context["binding_rev"],
                                embedding.shard_size,
                                embedding.metric,
                            )
                            async with self.factory() as db:
                                assets = _JobAssets(
                                    db, actor, self.originals,
                                    anchor_kb_id=context["anchor_kb_id"],
                                    processing_doc_id=context["processing_doc_id"],
                                )
                                emb_id = await MockEmbeddings(assets).execute(
                                    projection=job["projection"], force=bool(job.get("force_rebuild")),
                                    kb_id=context["anchor_kb_id"],
                                    doc_id=context["processing_doc_id"],
                                    build_id=build_id,
                                    service_id=service_id,
                                    request_key=self._key(
                                        "p78e", job["job_id"], build_id,
                                        profile.key, att_num,
                                    ),
                                    space=space,
                                    config_rev=context["config_rev"],
                                )
                        elif (
                            embedding.provider == provider_contract.PROVIDER
                            and embedding.identity == "siliconflow/provider-managed"
                            and embedding.model == provider_contract.MODEL
                            and embedding.revision == provider_contract.REVISION
                            and embedding.target_space == PROVIDER_TARGET_SPACE
                        ):
                            batch, checkpoint_sha = await self._provider_batch(
                                job, build_id, embedding,
                            )
                            space = provider_contract.Space(
                                embedding.dimension,
                                context["binding_rev"],
                                embedding.shard_size,
                                embedding.metric,
                            )
                            async with self.factory() as db:
                                assets = _JobAssets(
                                    db, actor, self.originals,
                                    anchor_kb_id=context["anchor_kb_id"],
                                    processing_doc_id=context["processing_doc_id"],
                                )
                                emb_id = await ProviderEmbeddings(assets).execute(
                                    projection=job["projection"],
                                    kb_id=context["anchor_kb_id"],
                                    doc_id=context["processing_doc_id"],
                                    build_id=build_id,
                                    service_id=service_id,
                                    request_key=self._key(
                                        "p78e", job["job_id"], build_id,
                                        profile.key, att_num,
                                    ),
                                    space=space,
                                    config_rev=context["config_rev"],
                                    batch=batch,
                                    checkpoint_sha256=checkpoint_sha,
                                )
                        else:
                            raise DocumentWorkerError(
                                "EMBEDDING_STAGE_UNAVAILABLE",
                                f"no Phase 5 executor for {embedding.provider}",
                            )
                        async with self.factory() as db:
                            stored = await embeddings_for_profile(
                                db,
                                processing_doc_id=context["processing_doc_id"],
                                build_id=build_id,
                                profile=profile,
                            )
                        if not any(item.embedding_id == emb_id for item in stored):
                            raise DocumentWorkerError(
                                "EMBEDDING_PROFILE_MISMATCH",
                                "persisted Embedding identity does not match refresh profile",
                            )
                        reused = False
                        await self._refresh_event(
                            job,
                            event_type="embedding.refresh.completed",
                            state="succeeded",
                            stage="EMBEDDING",
                            attempt_number=att_num,
                            detail={
                                "build_code": build.get("build_code"),
                                "embedding_id": str(emb_id),
                                "profile_key": profile.key,
                                "provider": embedding.provider,
                                "model": embedding.model,
                                "dimensions": embedding.dimension,
                            },
                        )
                    results.append({
                        "build_id": str(build_id),
                        "embedding_id": str(emb_id),
                        "reused": reused,
                        "state": "reused" if reused else "succeeded",
                    })
                    if not reused:
                        reused_all = False
                    build["embedding_id"] = emb_id
                    build["state"] = "embedding_ready"
                    build["reused"] = bool(reused)
                    build["message"] = None
                except (_JobCancelled, Lost):
                    raise
                except Exception as exc:
                    code = (
                        exc.code if isinstance(exc, DocumentWorkerError)
                        else type(exc).__name__
                    )
                    message = str(exc)[:800]
                    errors[str(build_id)] = f"{code}: {message}"
                    build["state"] = "failed"
                    build["message"] = f"{code}: {message}"
                    await self._refresh_event(
                        job,
                        event_type="embedding.refresh.failed",
                        state="failed",
                        stage="EMBEDDING",
                        attempt_number=att_num,
                        error_code=code,
                        error_message=message,
                        detail={
                            "build_code": build.get("build_code"),
                            "profile_key": profile.key,
                        },
                    )
                emb_detail = {
                    "profile_key": profile.key,
                    "embeddings": results,
                    "completed_builds": sum(
                        1 for item in build_states
                        if item["state"] in ("ready", "embedding_ready", "milvus_ready")
                    ),
                    "failed_builds": len(errors),
                    "errors": errors,
                }
                await self._update_refresh_stage_detail(
                    job["job_id"], "EMBEDDING", emb_detail,
                )
                await self._set_refresh_build_states(job, build_states)
            if errors:
                await self._update_refresh_stage_detail(
                    job["job_id"], "EMBEDDING",
                    {
                        "profile_key": profile.key,
                        "embeddings": results,
                        "completed_builds": len(results),
                        "failed_builds": len(errors),
                        "errors": errors,
                    },
                )
                await self._set_refresh_build_states(job, build_states)
                raise DocumentWorkerError(
                    "EMBEDDING_REFRESH_PARTIAL_FAILED",
                    "; ".join(errors.values())[:1800],
                )
            detail = {
                "profile_key": profile.key,
                "embeddings": results,
                "embedding_meta": {
                    item["embedding_id"]: {
                        "provider": embedding.provider,
                        "model": embedding.model,
                        "dim": embedding.dimension,
                        "reusable": bool(item["reused"]),
                    }
                    for item in results
                },
                "completed_builds": len(results),
                "failed_builds": 0,
                "errors": {},
            }
            await self._complete_stage_attempt(
                job, "EMBEDDING", srow_id, att_id, att_num, started,
                reused=reused_all,
                artifact_ids=[item["embedding_id"] for item in results],
                detail=detail,
            )
            return results
        except (_JobCancelled, Lost):
            raise
        except Exception as exc:
            wrapped = (
                exc if isinstance(exc, DocumentWorkerError)
                else DocumentWorkerError(
                    "EMBEDDING_REFRESH_EXCEPTION",
                    f"{type(exc).__name__}: {exc}"[:1800],
                )
            )
            await self._fail_stage_attempt(
                job, "EMBEDDING", srow_id, att_id, att_num, started, wrapped,
                detail={"profile_key": profile.key, "embeddings": results},
            )
            raise wrapped

    async def _refresh_dense_request_key(
        self,
        job,
        *,
        processing_doc_id: UUID,
        build_id: UUID,
        embedding_id: UUID,
        profile: EmbeddingProfile,
        attempt_number: int,
    ) -> str:
        stable = self._key(
            "p78d", job["job_id"], build_id, embedding_id, profile.key,
        )
        async with self.factory() as db:
            state = await db.scalar(text("""
                SELECT run_state FROM v5_runs
                 WHERE doc_id=:doc AND request_key=:key
                 ORDER BY created_at DESC LIMIT 1
            """), {"doc": processing_doc_id, "key": stable})
        if state == "failed":
            return self._key(
                "p78d", job["job_id"], build_id, embedding_id,
                profile.key, attempt_number,
            )
        return stable

    async def _milvus_stage_refresh(
        self,
        job,
        context,
        *,
        service_id: UUID,
        token: UUID,
        profile: EmbeddingProfile,
        build_states: list[dict],
        embedding_results: list[dict],
    ) -> list[dict]:
        milvus_stage = await self._get_stage_row(job["job_id"], "MILVUS")
        if milvus_stage and milvus_stage["state"] in ("succeeded", "reused"):
            raw = (milvus_stage.get("detail") or {}).get("resources")
            if isinstance(raw, list) and raw:
                return raw

        srow_id, att_id, att_num, started = await self._begin_stage_attempt(
            job, "MILVUS", service_id=service_id, token=token,
        )
        exec_actor_id, _actor = await self._refresh_actor_context(job, context)
        by_build = {str(item["build_id"]): item for item in embedding_results}
        state_by_build = {str(item["build_id"]): item for item in build_states}
        resources: list[dict] = []
        errors: dict[str, str] = {}
        reused_all = True
        try:
            async with self._milvus_adapter() as milvus_adapter:
                dense = DenseBuild(
                    self.factory, Bundles(self.originals), milvus_adapter,
                )
                for build in build_states:
                    build_id = build["build_id"]
                    embed_item = by_build.get(str(build_id))
                    if embed_item is None:
                        errors[str(build_id)] = "EMBEDDING_RESULT_MISSING"
                        build["state"] = "failed"
                        build["message"] = "EMBEDDING_RESULT_MISSING"
                        continue
                    embedding_id = UUID(embed_item["embedding_id"])
                    await self._check_cancelled(job["job_id"])
                    await self._heartbeat(job["job_id"], token)
                    try:
                        async with self.factory() as db:
                            existing_object = await valid_sealed_dense_for_embedding(
                                db,
                                processing_doc_id=context["processing_doc_id"],
                                build_id=build_id,
                                embedding_id=embedding_id,
                                profile=profile,
                                database=milvus_adapter.database,
                            )
                        if existing_object is not None:
                            object_id = existing_object
                            reused = True
                            await self._refresh_event(
                                job,
                                event_type="milvus.reused",
                                state="reused",
                                stage="MILVUS",
                                attempt_number=att_num,
                                detail={
                                    "build_code": build.get("build_code"),
                                    "embedding_id": str(embedding_id),
                                    "profile_key": profile.key,
                                },
                            )
                        else:
                            await self._refresh_event(
                                job,
                                event_type="milvus.refresh.started",
                                state="running",
                                stage="MILVUS",
                                attempt_number=att_num,
                                detail={
                                    "build_code": build.get("build_code"),
                                    "embedding_id": str(embedding_id),
                                    "profile_key": profile.key,
                                },
                            )
                            request_key = await self._refresh_dense_request_key(
                                job,
                                processing_doc_id=context["processing_doc_id"],
                                build_id=build_id,
                                embedding_id=embedding_id,
                                profile=profile,
                                attempt_number=att_num,
                            )
                            verified = await dense.execute(
                                kb_id=context["anchor_kb_id"],
                                doc_id=context["processing_doc_id"],
                                embedding_id=embedding_id,
                                actor_id=exec_actor_id,
                                service_id=service_id,
                                request_key=request_key,
                                attempts=2,
                            )
                            sealed = await DenseResourceService(
                                self.factory,
                            ).seal(verified)
                            object_id = sealed.stored_object.object_id
                            reused = False
                            await self._refresh_event(
                                job,
                                event_type="milvus.refresh.completed",
                                state="succeeded",
                                stage="MILVUS",
                                attempt_number=att_num,
                                detail={
                                    "build_code": build.get("build_code"),
                                    "embedding_id": str(embedding_id),
                                    "profile_key": profile.key,
                                },
                            )
                        resources.append({
                            "object_id": str(object_id),
                            "build_id": str(build_id),
                            "embedding_id": str(embedding_id),
                            "reused": reused,
                            "state": "reused" if reused else "succeeded",
                        })
                        if not reused:
                            reused_all = False
                        build["stored_object_id"] = object_id
                        build["state"] = "milvus_ready"
                        build["message"] = None
                    except (_JobCancelled, Lost):
                        raise
                    except Exception as exc:
                        code = (
                            exc.code if isinstance(exc, DocumentWorkerError)
                            else type(exc).__name__
                        )
                        message = str(exc)[:800]
                        errors[str(build_id)] = f"{code}: {message}"
                        build["state"] = "failed"
                        build["message"] = f"{code}: {message}"
                        await self._refresh_event(
                            job,
                            event_type="milvus.refresh.failed",
                            state="failed",
                            stage="MILVUS",
                            attempt_number=att_num,
                            error_code=code,
                            error_message=message,
                            detail={
                                "build_code": build.get("build_code"),
                                "embedding_id": str(embedding_id),
                                "profile_key": profile.key,
                            },
                        )
                    milvus_detail = {
                        "profile_key": profile.key,
                        "resources": resources,
                        "completed_builds": sum(
                            1 for item in build_states
                            if item["state"] in ("ready", "milvus_ready")
                        ),
                        "failed_builds": len(errors),
                        "errors": errors,
                    }
                    await self._update_refresh_stage_detail(
                        job["job_id"], "MILVUS", milvus_detail,
                    )
                    await self._set_refresh_build_states(job, build_states)
            if errors:
                await self._update_refresh_stage_detail(
                    job["job_id"], "MILVUS",
                    {
                        "profile_key": profile.key,
                        "resources": resources,
                        "completed_builds": len(resources),
                        "failed_builds": len(errors),
                        "errors": errors,
                    },
                )
                await self._set_refresh_build_states(job, build_states)
                raise DocumentWorkerError(
                    "MILVUS_REFRESH_PARTIAL_FAILED",
                    "; ".join(errors.values())[:1800],
                )
            detail = {
                "profile_key": profile.key,
                "resources": resources,
                "completed_builds": len(resources),
                "failed_builds": 0,
                "errors": {},
            }
            await self._complete_stage_attempt(
                job, "MILVUS", srow_id, att_id, att_num, started,
                reused=reused_all,
                artifact_ids=[item["object_id"] for item in resources],
                detail=detail,
            )
            return resources
        except (_JobCancelled, Lost):
            raise
        except Exception as exc:
            wrapped = (
                exc if isinstance(exc, DocumentWorkerError)
                else DocumentWorkerError(
                    "MILVUS_REFRESH_EXCEPTION",
                    f"{type(exc).__name__}: {exc}"[:1800],
                )
            )
            await self._fail_stage_attempt(
                job, "MILVUS", srow_id, att_id, att_num, started, wrapped,
                detail={"profile_key": profile.key, "resources": resources},
            )
            raise wrapped

    async def _execute_embedding_refresh(
        self, job, context, *, service_id: UUID, token: UUID,
    ) -> None:
        details = context.get("entry_details")
        if not isinstance(details, dict):
            raise DocumentWorkerError("REFRESH_DETAILS_MISSING")
        refresh = details.get("refresh")
        if not isinstance(refresh, dict):
            raise DocumentWorkerError("REFRESH_DETAILS_MISSING")
        embedding, profile = self._refresh_profile(context, refresh)
        build_states = await self._validate_refresh_builds(job, context, refresh)

        async with self.factory.begin() as db:
            await db.execute(text("""
                UPDATE v5_document_run_stages
                   SET state='skipped',reused=true,
                       detail='{"reason":"embedding_refresh_reuses_existing_builds"}'::jsonb,
                       updated_at=clock_timestamp()
                 WHERE job_id=:job AND stage IN ('MARKDOWN','VLM_CAPTION','CHUNK')
                   AND state IN ('pending','queued')
            """), {"job": job["job_id"]})
            await self._sync_stage_summary(db, job["job_id"])
        await self._set_refresh_build_states(job, build_states)
        await self._refresh_event(
            job,
            event_type="embedding_refresh.started",
            state="running",
            stage="EMBEDDING",
            detail={
                "profile_key": profile.key,
                "profile_display": profile.display_name,
                "dimensions": profile.dimension,
                "revision": profile.revision,
                "total_builds": len(build_states),
                "pending_builds": sum(
                    1 for item in build_states if item["state"] != "ready"
                ),
                "reused_builds": sum(
                    1 for item in build_states if item["state"] == "ready"
                ),
                "start_stage": "EMBEDDING",
                "target_stage": "PUBLISHED",
            },
        )

        embedding_results = await self._embedding_stage_refresh(
            job,
            context,
            service_id=service_id,
            token=token,
            embedding=embedding,
            profile=profile,
            build_states=build_states,
        )
        resource_results = await self._milvus_stage_refresh(
            job,
            context,
            service_id=service_id,
            token=token,
            profile=profile,
            build_states=build_states,
            embedding_results=embedding_results,
        )

        pub_stage = await self._get_stage_row(job["job_id"], "PUBLISHED")
        if (
            pub_stage
            and pub_stage["state"] in ("succeeded", "reused")
            and isinstance((pub_stage.get("detail") or {}).get("index_versions"), list)
        ):
            for build in build_states:
                build["state"] = "completed"
                build["message"] = None
            await self._set_refresh_build_states(job, build_states)
            return

        srow_id, att_id, att_num, started = await self._begin_stage_attempt(
            job, "PUBLISHED", service_id=service_id, token=token,
        )
        try:
            if not await self._check_actor_publish_permission(
                job["requested_by"], job["document_id"],
            ):
                raise DocumentWorkerError(
                    "PUBLISH_PERMISSION_INSUFFICIENT",
                    "operator no longer manages all active KB links",
                )
            by_build = {item["build_id"]: item for item in resource_results}
            publication_resources: list[tuple[UUID, UUID, UUID]] = []
            for build in build_states:
                item = by_build.get(str(build["build_id"]))
                if item is None or build.get("embedding_id") is None:
                    raise DocumentWorkerError("REFRESH_RESOURCE_SET_INCOMPLETE")
                publication_resources.append((
                    UUID(item["object_id"]),
                    build["build_id"],
                    build["embedding_id"],
                ))
            published_map = await DocumentPublicationService(
                self.factory, IndexVersionService(self.factory),
            ).publish_many(
                document_id=job["document_id"],
                resources=publication_resources,
            )
            version_ids = [
                str(value) for value in published_map.values() if value is not None
            ]
            async with self.factory() as db:
                try:
                    current_default = await resolve_default_embedding_profile(db)
                    current_key = current_default.key
                    current_error = None
                except (_JobCancelled, Lost):
                    raise
                except Exception as exc:
                    current_default = None
                    current_key = None
                    current_error = getattr(exc, "code", type(exc).__name__)
            default_changed = current_key != profile.key
            for build in build_states:
                build["state"] = "completed"
                build["message"] = None
            await self._set_refresh_build_states(job, build_states)

            def finish_refresh(value: dict) -> None:
                value.update({
                    "completed_builds": len(build_states),
                    "pending_builds": 0,
                    "default_changed": default_changed,
                    "current_default_matches": not default_changed,
                    "message": (
                        "任务执行期间系统默认 Embedding Profile 已变更；"
                        "本次按任务快照完成，文档仍需按新默认再次更新。"
                        if default_changed
                        else "Embedding 补齐与索引发布已完成。"
                    ),
                })

            await self._update_refresh_entry(job, finish_refresh)
            detail = {
                "profile_key": profile.key,
                "published_kbs": [str(kb) for kb in published_map],
                "index_versions": version_ids,
                "index_version_count": len(version_ids),
                "current_default_matches": not default_changed,
                "current_default_error": current_error,
                "completed_builds": len(build_states),
            }
            await self._complete_stage_attempt(
                job, "PUBLISHED", srow_id, att_id, att_num, started,
                reused=False,
                artifact_ids=version_ids,
                detail=detail,
            )
            await self._refresh_event(
                job,
                event_type="index.published",
                state="succeeded",
                stage="PUBLISHED",
                attempt_number=att_num,
                detail={
                    "profile_key": profile.key,
                    "index_version_count": len(version_ids),
                    "default_changed": default_changed,
                    "completed_builds": len(build_states),
                },
            )
            await self._refresh_event(
                job,
                event_type="embedding_refresh.completed",
                state="succeeded",
                stage="PUBLISHED",
                attempt_number=att_num,
                detail={
                    "profile_key": profile.key,
                    "completed_builds": len(build_states),
                    "default_changed": default_changed,
                },
            )
        except (_JobCancelled, Lost):
            raise
        except Exception as exc:
            code = (
                exc.code if isinstance(exc, DocumentWorkerError)
                else type(exc).__name__
            )
            await self._refresh_event(
                job,
                event_type="embedding_refresh.failed",
                state="failed",
                stage="PUBLISHED",
                attempt_number=att_num,
                error_code=code,
                error_message=str(exc)[:1800],
                detail={"profile_key": profile.key},
            )
            await self._fail_stage_attempt(
                job, "PUBLISHED", srow_id, att_id, att_num, started, exc,
                detail={"profile_key": profile.key},
            )
            raise

    async def _execute_pipeline(self, job, context, *, token: UUID) -> None:
        service_id, _ = await self._service_id_and_epoch()
        requested_target = DocumentStage(job.get("target_stage") or "PUBLISHED")
        target_stage = complete_vector_target(requested_target)
        if target_stage != requested_target:
            job = {**job, "target_stage": target_stage.value}
            async with self.factory.begin() as db:
                await db.execute(text("""
                    UPDATE v5_document_update_jobs
                       SET target_stage=:target
                     WHERE job_id=:job
                """), {"target": target_stage.value, "job": job["job_id"]})
        start_stage = DocumentStage(job.get("start_stage") or "MARKDOWN")
        force_rebuild = bool(job.get("force_rebuild", False))
        target_idx = stage_index(target_stage)
        start_idx = stage_index(start_stage)

        if target_idx > stage_index(get_max_open_stage()):
            raise DocumentWorkerError("STAGE_LOCKED", f"{target_stage.value} exceeds maximum open stage")

        if not await self._check_actor_process_permission(job["requested_by"], job["document_id"]):
            raise DocumentWorkerError("PROCESS_PERMISSION_DENIED", "operator lacks current V5 management permission")

        await self._ensure_stages_initialized(job)
        async with self.factory.begin() as db:
            await record_processing_event(
                db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=job["job_id"],
                run_number=int(job.get("run_number") or 1),
                event_type="run.started",
                state="running",
                actor_id=job["requested_by"],
                executor_type="worker",
                detail={
                    "start_stage": start_stage.value,
                    "target_stage": target_stage.value,
                    "force_rebuild": force_rebuild,
                },
            )

        entry_details = context.get("entry_details")
        try:
            structure_bundle.require_native_job(
                entry_details, before_chunk=target_idx < stage_index(DocumentStage.CHUNK),
            )
        except ValueError:
            raise DocumentWorkerError("DOCUMENT_RULES_UNAVAILABLE") from None
        rules = entry_details["document_rules"]
        job = {**job, "projection": rules["projection"]}
        if entry_details.get("purpose") == "embedding_refresh":
            await self._execute_embedding_refresh(
                job, context, service_id=service_id, token=token,
            )
            return

        exec_actor_id = await self._resolve_dense_anchor_actor(
            job["requested_by"], context["processing_doc_id"],
        )
        async with self.factory.begin() as db:
            exec_epoch = await db.scalar(text("""
                SELECT auth_epoch FROM principals WHERE principal_id=:pid
            """), {"pid": exec_actor_id})
        actor = PrincipalContext(exec_actor_id, int(exec_epoch or 0))
        missing = job["missing"] if isinstance(job["missing"], list) else []

        # ---- Stage 1: MARKDOWN ----
        await self._check_cancelled(job["job_id"])
        await self._heartbeat(job["job_id"], token)
        md_stage = await self._get_stage_row(job["job_id"], "MARKDOWN")
        md_force = force_rebuild and stage_index(DocumentStage.MARKDOWN) >= start_idx
        if md_stage and md_stage["state"] in ("succeeded", "reused") and md_stage["artifact_ids"]:
            markdown_id = UUID(md_stage["artifact_ids"][0])
            md_reused_in_chain = True
        else:
            srow_id, att_id, att_num, started = await self._begin_stage_attempt(
                job, "MARKDOWN", service_id=service_id, token=token,
            )
            try:
                markdown = await self._materialize_markdown(
                    job["document_id"], job["source_version_id"],
                    force_rebuild=md_force, actor_id=exec_actor_id, modern=True,
                    parser_key=rules.get("parser"), quality=True,
                )
                markdown_id = markdown.markdown_id
                md_reused_in_chain = markdown.reused
                await self._complete_stage_attempt(
                    job, "MARKDOWN", srow_id, att_id, att_num, started,
                    reused=markdown.reused,
                    artifact_ids=[str(markdown_id)],
                    reused_from_job_id=markdown.reused_from_job_id,
                    reused_from_run_number=markdown.reused_from_run_number,
                    detail={"markdown_kind": markdown.kind, "structure": markdown.structure},
                )
            except Exception as exc:
                await self._fail_stage_attempt(job, "MARKDOWN", srow_id, att_id, att_num, started, exc)
                raise

        if target_idx < stage_index(DocumentStage.VLM_CAPTION):
            return

        # ---- Stage 1.5: VLM_CAPTION ----
        await self._check_cancelled(job["job_id"])
        await self._heartbeat(job["job_id"], token)
        vlm_stage = await self._get_stage_row(job["job_id"], "VLM_CAPTION")
        vlm_force = force_rebuild and stage_index(DocumentStage.VLM_CAPTION) >= start_idx
        requested_vlm_model_id = entry_details.get("vlm_model_id") if isinstance(entry_details, dict) else None
        if isinstance(entry_details, dict) and entry_details.get("analyze_images") is False:
            # The API marked the stage skipped at acceptance. Keep the parsed Markdown.
            pass
        elif vlm_stage and vlm_stage["state"] in ("succeeded", "reused") and vlm_stage["artifact_ids"]:
            markdown_id = UUID(vlm_stage["artifact_ids"][0])
        else:
            srow_id, att_id, att_num, started = await self._begin_stage_attempt(
                job, "VLM_CAPTION", service_id=service_id, token=token,
            )
            try:
                new_md_id, vlm_detail, vlm_reused = await self._materialize_vlm_caption(
                    job["document_id"],
                    job["source_version_id"],
                    markdown_id,
                    force_rebuild=vlm_force, job_id=job["job_id"],
                    actor_id=exec_actor_id,
                    vlm_model_id=requested_vlm_model_id, modern=True, rules=rules,
                )
                markdown_id = new_md_id
                await self._complete_stage_attempt(
                    job, "VLM_CAPTION", srow_id, att_id, att_num, started,
                    reused=vlm_reused,
                    artifact_ids=[str(markdown_id)],
                    detail=vlm_detail,
                )
            except Exception as exc:
                await self._fail_stage_attempt(job, "VLM_CAPTION", srow_id, att_id, att_num, started, exc)
                raise

        if entry_details.get("auto_document_ai") is True:
            await self._check_cancelled(job["job_id"])
            await self._heartbeat(job["job_id"], token)
            await self._enqueue_document_ai(job, markdown_id, entry_details.get("document_ai_kb_id"))

        if target_idx < stage_index(DocumentStage.CHUNK):
            return

        snapshot = entry_details["chunk_snapshot"]
        if any(item["chunker_id"] not in snapshot for item in missing):
            raise DocumentWorkerError("CHUNK_SNAPSHOT_MISMATCH")

        # ---- Stage 2: CHUNK ----
        await self._check_cancelled(job["job_id"])
        await self._heartbeat(job["job_id"], token)
        chunk_stage = await self._get_stage_row(job["job_id"], "CHUNK")
        chunk_force = force_rebuild and stage_index(DocumentStage.CHUNK) >= start_idx
        builds: dict[str, UUID] = {}
        chunk_reused_all = False
        if chunk_stage and chunk_stage["state"] in ("succeeded", "reused") and chunk_stage["detail"].get("builds"):
            builds = {k: UUID(v) for k, v in chunk_stage["detail"]["builds"].items()}
            if builds.keys() != snapshot.keys():
                raise DocumentWorkerError("CHUNK_SNAPSHOT_MISMATCH")
            chunk_reused_all = True
        else:
            srow_id, att_id, att_num, started = await self._begin_stage_attempt(
                job, "CHUNK", service_id=service_id, token=token,
            )
            try:
                chunk_counts: dict[str, int] = {}
                reused_any = False
                reused_count = 0
                rf_job: UUID | None = None
                rf_num: int | None = None
                async with self.factory() as db:
                    assets = _JobAssets(
                        db, actor, self.originals,
                        anchor_kb_id=context["anchor_kb_id"],
                        processing_doc_id=context["processing_doc_id"],
                    )
                    for strategy_id, computation in snapshot.items():
                        req_seed = (
                            "s78b", job["job_id"], markdown_id,
                            strategy_id, computation["strategy_revision"],
                            att_num if chunk_force else 0,
                        )
                        built = await ChunkBuildService(assets).build(
                            kb_id=context["anchor_kb_id"],
                            doc_id=context["processing_doc_id"],
                            markdown_id=markdown_id,
                            strategy_id=strategy_id,
                            request_key=self._key(*req_seed),
                            service_id=service_id,
                            accepted_snapshot=computation,
                            force=chunk_force,
                        )
                        if built.strategy_id != strategy_id:
                            raise DocumentWorkerError("CHUNK_STRATEGY_MISMATCH")
                        if not chunk_force and md_reused_in_chain:
                            producer = await self._chunk_producer(
                                job["document_id"], job["source_version_id"], built.build_id,
                            )
                            if producer:
                                reused_any = True
                                reused_count += 1
                                rf_job = rf_job or producer["job_id"]
                                rf_num = rf_num or producer["run_number"]
                        from app.services.lexical_index import publish
                        async with db.begin():
                            await publish(db, context["processing_doc_id"], built.build_id,
                                          projection=job["projection"])
                        builds[strategy_id] = built.build_id
                        chunk_counts[str(built.build_id)] = int(getattr(built, "chunk_count", 0) or 0)
                chunk_reused_all = reused_any and reused_count == len(snapshot)
                await self._complete_stage_attempt(
                    job, "CHUNK", srow_id, att_id, att_num, started,
                    reused=chunk_reused_all,
                    artifact_ids=[str(v) for v in builds.values()],
                    reused_from_job_id=rf_job if chunk_reused_all else None,
                    reused_from_run_number=rf_num if chunk_reused_all else None,
                    detail={
                        "builds": {k: str(v) for k, v in builds.items()},
                        "chunk_counts": chunk_counts,
                        "reused_count": reused_count,
                    },
                )
            except Exception as exc:
                await self._fail_stage_attempt(job, "CHUNK", srow_id, att_id, att_num, started, exc)
                raise

        if target_idx < stage_index(DocumentStage.EMBEDDING):
            return

        # Resolve embedding configurations (prefer frozen Run snapshot over live defaults)
        from app.services.document_management import resolve_run_embeddings

        async with self.factory.begin() as db:
            if self.embeddings is not None:
                resolved_list = list(self.embeddings)
            else:
                snap = await db.scalar(text("""
                    SELECT details->'embedding_snapshot'
                      FROM v5_document_processing_entries
                     WHERE entry_id=:entry
                """), {"entry": job["entry_id"]})
                if isinstance(snap, list):
                    resolved_list = [EmbeddingComputation(**item) for item in snap if isinstance(item, dict)]
                else:
                    resolved_list = await resolve_run_embeddings(db)
            embeddings_map = {item.identity: item for item in resolved_list}
        pairs: list[tuple[str, str]] = []
        if missing:
            for item in missing:
                if isinstance(item, dict):
                    sid, eid = item.get("chunker_id"), item.get("embedding_identity")
                    if sid in builds and eid in embeddings_map:
                        pairs.append((sid, eid))
        else:
            for sid in builds:
                for eid in embeddings_map:
                    pairs.append((sid, eid))
        pairs = list(dict.fromkeys(pairs))

        # ---- Stage 3: EMBEDDING ----
        await self._check_cancelled(job["job_id"])
        await self._heartbeat(job["job_id"], token)
        emb_stage = await self._get_stage_row(job["job_id"], "EMBEDDING")
        emb_force = force_rebuild and stage_index(DocumentStage.EMBEDDING) >= start_idx
        embedding_ids: list[tuple[UUID, UUID, str, bool]] = []  # (build_id, emb_id, identity, reused)
        if emb_stage and emb_stage["state"] in ("succeeded", "reused") and emb_stage["detail"].get("pairs"):
            for item in emb_stage["detail"]["pairs"]:
                embedding_ids.append((
                    UUID(item["build_id"]), UUID(item["embedding_id"]),
                    item["embedding_identity"], True,
                ))
        else:
            srow_id, att_id, att_num, started = await self._begin_stage_attempt(
                job, "EMBEDDING", service_id=service_id, token=token,
            )
            try:
                if not pairs:
                    raise DocumentWorkerError(
                        "EMBEDDING_STAGE_UNAVAILABLE",
                        "no enabled embedding configuration matches the document builds",
                    )
                reused_count = 0
                emb_meta: dict[str, dict] = {}
                async with self.factory() as db:
                    assets = _JobAssets(
                        db, actor, self.originals,
                        anchor_kb_id=context["anchor_kb_id"],
                        processing_doc_id=context["processing_doc_id"],
                    )
                    for strategy_id, embedding_identity in pairs:
                        build_id = builds[strategy_id]
                        embedding = embeddings_map[embedding_identity]
                        if embedding.provider == "cdp.local.mock":
                            if embedding.identity != "mock:sha256:1":
                                raise DocumentWorkerError(
                                    "EMBEDDING_IDENTITY_UNSUPPORTED",
                                    "only the existing S7.4 mock identity can enter the frozen S7.6 chain",
                                )
                            space = Space(
                                embedding.dimension, context["binding_rev"],
                                embedding.shard_size, embedding.metric,
                            )
                            emb_id = await MockEmbeddings(assets).execute(
                                projection=job["projection"], force=emb_force,
                                kb_id=context["anchor_kb_id"],
                                doc_id=context["processing_doc_id"],
                                build_id=build_id,
                                service_id=service_id,
                                request_key=self._key(
                                    "s78e", job["job_id"], build_id, embedding.identity,
                                    att_num if emb_force else 0,
                                ),
                                space=space,
                                config_rev=context["config_rev"],
                            )
                            embedding_ids.append((build_id, emb_id, embedding.identity, False))
                            emb_meta[str(emb_id)] = {"provider": embedding.provider, "model": embedding.model, "dim": embedding.dimension, "reusable": True}
                        elif (
                            embedding.provider == provider_contract.PROVIDER
                            and embedding.identity == "siliconflow/provider-managed"
                            and embedding.model == provider_contract.MODEL
                            and embedding.revision == provider_contract.REVISION
                            and embedding.target_space == PROVIDER_TARGET_SPACE
                        ):
                            # S7.7 contract: provider-v1 is NEVER cross-run reusable (revision_verified=False, reusable=False)
                            batch, checkpoint_sha256 = await self._provider_batch(
                                job, build_id, embedding,
                            )
                            space = provider_contract.Space(
                                embedding.dimension, context["binding_rev"],
                                embedding.shard_size, embedding.metric,
                            )
                            emb_id = await ProviderEmbeddings(assets).execute(
                                projection=job["projection"],
                                kb_id=context["anchor_kb_id"],
                                doc_id=context["processing_doc_id"],
                                build_id=build_id,
                                service_id=service_id,
                                request_key=self._key(
                                    "s78e", job["job_id"], build_id, embedding.identity, att_num,
                                ),
                                space=space,
                                config_rev=context["config_rev"],
                                batch=batch,
                                checkpoint_sha256=checkpoint_sha256,
                            )
                            embedding_ids.append((build_id, emb_id, embedding.identity, False))
                            emb_meta[str(emb_id)] = {
                                "provider": embedding.provider, "model": embedding.model,
                                "dim": embedding.dimension, "revision": embedding.revision,
                                "revision_verified": False, "reusable": False,
                            }
                        else:
                            raise DocumentWorkerError(
                                "EMBEDDING_STAGE_UNAVAILABLE",
                                f"no S7.6-compatible executor for {embedding.provider}",
                            )
                emb_reused_all = reused_count > 0 and reused_count == len(embedding_ids)
                await self._complete_stage_attempt(
                    job, "EMBEDDING", srow_id, att_id, att_num, started,
                    reused=emb_reused_all,
                    artifact_ids=[str(item[1]) for item in embedding_ids],
                    detail={
                        "pairs": [
                            {"build_id": str(b), "embedding_id": str(e), "embedding_identity": ident}
                            for b, e, ident, _ in embedding_ids
                        ],
                        "embedding_meta": emb_meta,
                    },
                )
            except Exception as exc:
                await self._fail_stage_attempt(job, "EMBEDDING", srow_id, att_id, att_num, started, exc)
                raise

        if {item[0] for item in embedding_ids} != set(builds.values()):
            raise DocumentWorkerError("CHUNK_SNAPSHOT_MISMATCH")
        if target_idx < stage_index(DocumentStage.MILVUS):
            return

        # ---- Stage 4: MILVUS ----
        await self._check_cancelled(job["job_id"])
        await self._heartbeat(job["job_id"], token)
        milvus_stage = await self._get_stage_row(job["job_id"], "MILVUS")
        milvus_force = force_rebuild and stage_index(DocumentStage.MILVUS) >= start_idx
        prepared: list[tuple[UUID, UUID, UUID]] = []
        if milvus_stage and milvus_stage["state"] in ("succeeded", "reused") and milvus_stage["detail"].get("resources"):
            for item in milvus_stage["detail"]["resources"]:
                prepared.append((UUID(item["object_id"]), UUID(item["build_id"]), UUID(item["embedding_id"])))
        else:
            srow_id, att_id, att_num, started = await self._begin_stage_attempt(
                job, "MILVUS", service_id=service_id, token=token,
            )
            try:
                reused_count = 0
                dense_actor = exec_actor_id
                async with self._milvus_adapter() as milvus_adapter:
                    dense = DenseBuild(self.factory, Bundles(self.originals), milvus_adapter)
                    for build_id, emb_id, _, emb_was_reused in embedding_ids:
                        if not milvus_force and emb_was_reused:
                            reused_obj = await self._find_reusable_sealed_dense(
                                context["processing_doc_id"], build_id, emb_id,
                            )
                            if reused_obj is not None:
                                prepared.append((reused_obj, build_id, emb_id))
                                reused_count += 1
                                continue
                        verified = await dense.execute(
                            kb_id=context["anchor_kb_id"],
                            doc_id=context["processing_doc_id"],
                            embedding_id=emb_id,
                            actor_id=dense_actor,
                            service_id=service_id,
                            request_key=self._key(
                                "s78d", job["job_id"], job["attempt_count"], att_num,
                                build_id, emb_id,
                            ),
                            attempts=2,
                        )
                        sealed = await DenseResourceService(self.factory).seal(verified)
                        prepared.append((sealed.stored_object.object_id, build_id, emb_id))
                milvus_reused_all = reused_count > 0 and reused_count == len(prepared)
                await self._complete_stage_attempt(
                    job, "MILVUS", srow_id, att_id, att_num, started,
                    reused=milvus_reused_all,
                    artifact_ids=[str(item[0]) for item in prepared],
                    detail={
                        "resources": [
                            {"object_id": str(o), "build_id": str(b), "embedding_id": str(e)}
                            for o, b, e in prepared
                        ],
                    },
                )
            except Exception as exc:
                await self._fail_stage_attempt(job, "MILVUS", srow_id, att_id, att_num, started, exc)
                raise

        if target_idx < stage_index(DocumentStage.PUBLISHED):
            return

        if {(bid, eid) for _, bid, eid in prepared} != {
            (bid, eid) for bid, eid, _, _ in embedding_ids
        }:
            raise DocumentWorkerError("CHUNK_SNAPSHOT_MISMATCH")
        # ---- Stage 5: PUBLISHED (strictly separate from MILVUS) ----
        await self._check_cancelled(job["job_id"])
        await self._heartbeat(job["job_id"], token)
        srow_id, att_id, att_num, started = await self._begin_stage_attempt(
            job, "PUBLISHED", service_id=service_id, token=token,
        )
        try:
            # Re-check §4.4 full multi-KB publish permission right before switching pointers
            if not await self._check_actor_publish_permission(job["requested_by"], job["document_id"]):
                raise DocumentWorkerError(
                    "PUBLISH_PERMISSION_INSUFFICIENT",
                    "operator does not manage all active KBs linked to this document",
                )
            published_map: dict[UUID, UUID | None] = {}
            if prepared:
                published_map = await DocumentPublicationService(
                    self.factory, IndexVersionService(self.factory),
                ).publish_many(
                    document_id=job["document_id"], resources=prepared,
                )
            version_ids = [str(vid) for vid in published_map.values() if vid is not None]
            await self._complete_stage_attempt(
                job, "PUBLISHED", srow_id, att_id, att_num, started,
                reused=False,
                artifact_ids=version_ids,
                detail={"published_kbs": [str(kb) for kb in published_map.keys()]},
            )
            async with self.factory.begin() as db:
                await record_processing_event(
                    db,
                    document_id=job["document_id"],
                    source_version_id=job["source_version_id"],
                    job_id=job["job_id"],
                    run_number=int(job.get("run_number") or 1),
                    stage="PUBLISHED",
                    attempt_number=att_num,
                    event_type="index.published",
                    state="succeeded",
                    actor_id=job["requested_by"],
                    executor_type="worker",
                    detail={"index_version_count": len(version_ids)},
                )
        except Exception as exc:
            await self._fail_stage_attempt(job, "PUBLISHED", srow_id, att_id, att_num, started, exc)
            raise

    async def _finish_success(self, job, token: UUID, *, db=None):
        async with (self.factory.begin() if db is None else nullcontext(db)) as db:
            result = await db.execute(text("""
                UPDATE v5_document_update_jobs
                   SET state='succeeded',missing='[]'::jsonb,
                       lease_token=NULL,lease_expires_at=NULL,
                       finished_at=clock_timestamp(),last_error=NULL
                 WHERE job_id=:job AND state='running' AND lease_token=:token
                RETURNING entry_id
            """), {"job": job["job_id"], "token": token})
            entry_id = result.scalar_one_or_none()
            if entry_id is None:
                raise Lost("document job lease changed before completion")
            await db.execute(text("""
                UPDATE v5_document_processing_entries
                   SET state='succeeded',updated_at=clock_timestamp(),
                       details=details || jsonb_build_object('missing_count',0)
                 WHERE entry_id=:entry
            """), {"entry": entry_id})
            await record_processing_event(
                db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=job["job_id"],
                run_number=int(job.get("run_number") or 1),
                event_type="run.succeeded",
                state="succeeded",
                actor_id=job["requested_by"],
                executor_type="worker",
                detail={"target_stage": job.get("target_stage") or "PUBLISHED"},
            )

    async def _finish_cancelled(self, job, token: UUID):
        async with self.factory.begin() as db:
            result = await db.execute(text("""
                UPDATE v5_document_update_jobs
                   SET state='cancelled',
                       lease_token=NULL,lease_expires_at=NULL,
                       finished_at=clock_timestamp()
                 WHERE job_id=:job AND state='running' AND lease_token=:token
                RETURNING entry_id
            """), {"job": job["job_id"], "token": token})
            entry_id = result.scalar_one_or_none()
            if entry_id is not None:
                await db.execute(text("""
                    UPDATE v5_document_run_attempts
                       SET state='cancelled', finished_at=clock_timestamp()
                     WHERE job_id=:job AND state='running'
                """), {"job": job["job_id"]})
                await db.execute(text("""
                    UPDATE v5_document_run_stages
                       SET state='cancelled', updated_at=clock_timestamp()
                     WHERE job_id=:job AND state IN ('pending','queued','running')
                """), {"job": job["job_id"]})
                await db.execute(text("""
                    UPDATE v5_document_processing_entries
                       SET state='cancelled',updated_at=clock_timestamp()
                     WHERE entry_id=:entry
                """), {"entry": entry_id})
                await self._sync_stage_summary(db, job["job_id"])
                await record_processing_event(
                    db,
                    document_id=job["document_id"],
                    source_version_id=job["source_version_id"],
                    job_id=job["job_id"],
                    run_number=int(job.get("run_number") or 1),
                    event_type="run.cancelled",
                    state="cancelled",
                    actor_id=job["requested_by"],
                    executor_type="worker",
                    detail={"cancelled_while": "running"},
                )

    async def _finish_failed(self, job, token: UUID, error: Exception, *, db=None):
        code = error.code if isinstance(error, DocumentWorkerError) else type(error).__name__
        err_text = f"{code}: {error}"[:2000]
        if job.get("run_kind") == "document_ai":
            err_text = code
        elif str(error) == "CONFIDENTIAL_TARGET_DENIED":
            code = str(error)
            err_text = f"{code}: 保密内容仅允许发送至部署授权的本地服务"
        async with (self.factory.begin() if db is None else nullcontext(db)) as db:
            result = await db.execute(text("""
                UPDATE v5_document_update_jobs
                   SET state='failed',last_error=:error,
                       lease_token=NULL,lease_expires_at=NULL,
                       finished_at=clock_timestamp()
                 WHERE job_id=:job AND state='running' AND lease_token=:token
                RETURNING entry_id
            """), {
                "job": job["job_id"], "token": token, "error": err_text,
            })
            entry_id = result.scalar_one_or_none()
            if entry_id is not None:
                entry_row = (await db.execute(text("""
                    SELECT e.details
                      FROM v5_document_processing_entries e
                     WHERE e.entry_id=:entry
                     FOR UPDATE
                """), {"entry": entry_id})).mappings().one_or_none()
                details = (
                    entry_row["details"]
                    if entry_row is not None
                    and isinstance(entry_row["details"], dict)
                    else {}
                )
                refresh = (
                    details.get("refresh")
                    if isinstance(details.get("refresh"), dict) else {}
                )
                entry_state = "failed"
                if (
                    details.get("purpose") == "embedding_refresh"
                    and int(refresh.get("completed_builds") or 0) > 0
                    and int(refresh.get("pending_builds") or 0) > 0
                ):
                    entry_state = "partial_failed"
                if details.get("purpose") == "embedding_refresh":
                    refresh = {
                        **refresh,
                        "message": err_text,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    details = {**details, "refresh": refresh}
                await db.execute(text("""
                    UPDATE v5_document_processing_entries
                       SET state=:entry_state,updated_at=clock_timestamp(),
                           details=CAST(:details AS jsonb)
                     WHERE entry_id=:entry
                """), {
                    "entry": entry_id,
                    "entry_state": entry_state,
                    "details": json.dumps(
                        {**details, "error": err_text},
                        ensure_ascii=False, separators=(",", ":"), default=str,
                    ),
                })
                await record_processing_event(
                    db,
                    document_id=job["document_id"],
                    source_version_id=job["source_version_id"],
                    job_id=job["job_id"],
                    run_number=int(job.get("run_number") or 1),
                    event_type="run.failed",
                    state="failed",
                    actor_id=job["requested_by"],
                    executor_type="worker",
                    error_code=code,
                    error_message=err_text,
                )

    async def _enqueue_document_ai(self, job, markdown_id: UUID, kb_id: str | None) -> None:
        try:
            from app.services.document_ai import auto_enqueue_document_ai

            async with self.factory.begin() as db:
                await auto_enqueue_document_ai(
                    db, actor_id=job["requested_by"], document_id=job["document_id"],
                    markdown_version_id=markdown_id, kb_id=UUID(kb_id) if kb_id else None,
                    originals=self.originals,
                )
        except Exception as exc:
            # A failed secondary enqueue must not roll back Markdown or fail publication.
            try:
                async with self.factory.begin() as db:
                    await record_processing_event(
                        db, document_id=job["document_id"], source_version_id=job["source_version_id"],
                        job_id=job["job_id"], run_number=job["run_number"],
                        event_type="document_ai.skipped", state="skipped", actor_id=job["requested_by"],
                        executor_type="worker", error_code=_ai_error_code(exc),
                    )
            except Exception as audit_error:
                logger.warning("document AI submission event for run %s failed (%s)",
                               job["job_id"], type(audit_error).__name__)

    @staticmethod
    async def _check_ai_lease(db, job):
        cancelled = await db.scalar(text("""
            SELECT cancellation_requested_at IS NOT NULL FROM v5_document_update_jobs
             WHERE job_id=:job AND state='running' AND lease_token=:token
               AND lease_expires_at>clock_timestamp() FOR UPDATE
        """), {"job": job["job_id"], "token": job["lease_token"]})
        if cancelled is None:
            raise Lost("document AI lease expired")
        if cancelled:
            raise _JobCancelled()

    async def _execute_document_ai(self, job) -> bool:
        from app.services.document_ai import Blocked, execute_document_ai

        token = job["lease_token"]
        attempt = await self._begin_stage_attempt(
            job, "DOCUMENT_AI", service_id=job["worker_id"], token=token,
        )
        completed = False

        async def on_success(db):
            # Write the result, attempt and job under the same cancellation fence.
            nonlocal completed
            await self._check_ai_lease(db, job)
            await self._complete_stage_attempt(
                job, "DOCUMENT_AI", *attempt, reused=False, artifact_ids=[], db=db,
            )
            await self._finish_success(job, token, db=db)
            completed = True

        try:
            await execute_document_ai(
                self.factory, job=job, token=token, originals=self.originals, on_success=on_success,
            )
            if not completed:
                raise Blocked("DOCUMENT_AI_RESULT_MISSING")
            return True
        except (Lost, _JobCancelled):
            raise
        except Exception as exc:
            error = DocumentWorkerError(_ai_error_code(exc))
            async with self.factory.begin() as db:
                await self._check_ai_lease(db, job)
                await self._fail_stage_attempt(job, "DOCUMENT_AI", *attempt, error, db=db)
                await self._finish_failed(job, token, error, db=db)
            return False

    async def run_once(self) -> bool | None:
        if get_max_open_stage() == DocumentStage.UPLOAD:
            return False
        async with self.factory.begin() as db:
            service_id, _ = await self._internal_service(db)
        job = await self._claim(service_id)
        if job is None:
            return None
        job = dict(job)
        token = job["lease_token"]
        stopped = asyncio.Event()
        renewal = asyncio.create_task(self._pulse(job["job_id"], token, stopped))
        try:
            await self._check_cancelled(job["job_id"])
            ai_job = job.get("run_kind") == "document_ai"
            context = None if ai_job else await self._job_context(job)
            from app.services.model_egress import content_scope, recheck_worker, worker_resource
            from app.services.model_calls import call_context
            async with self.factory() as db:
                engine = db.bind
            with worker_resource(self.factory, job["document_id"]), content_scope(False), call_context(
                manager=engine, actor_id=job["requested_by"], job_id=job["job_id"],
                resource_id=job["document_id"], retry_count=max(0, job["attempt_count"] - 1),
            ):
                await recheck_worker()
                if ai_job:
                    return await self._execute_document_ai(job)
                await self._execute_pipeline(job, context, token=token)
            await self._check_cancelled(job["job_id"])
            await self._finish_success(job, token)
            return True
        except _JobCancelled:
            await self._finish_cancelled(job, token)
            return False
        except Lost:
            return False
        except Exception as exc:
            if job.get("run_kind") == "document_ai":
                # Avoid logging raw SQL parameters or provider failures. A broken
                # transaction is recovered by the existing worker lease.
                logger.warning("document AI run %s interrupted (%s)", job["job_id"], type(exc).__name__)
                return False
            logger.exception("document update job %s failed", job["job_id"])
            try:
                await self._finish_failed(job, token, exc)
            except Exception:
                pass
            return False
        finally:
            stopped.set()
            renewal.cancel()
            await asyncio.gather(renewal, return_exceptions=True)

    async def _service_id_and_epoch(self):
        async with self.factory.begin() as db:
            return await self._internal_service(db)


def caption_client(runtime):
    import httpx

    limit = runtime.timeout
    return httpx.AsyncClient(
        headers={"Authorization": "Bearer " + runtime.key.get_secret_value()} if runtime.key.get_secret_value() else {},
        timeout=httpx.Timeout(connect=min(15, limit), read=limit, write=min(60, limit), pool=min(15, limit)),
        transport=runtime.transport(), trust_env=False, follow_redirects=False,
    )


async def caption_model(db, requested):
    selected = UUID(requested) if requested else await db.scalar(
        text("SELECT vlm_caption_model_id FROM system_default_models WHERE singleton")
    )
    if not selected and await db.scalar(text("SELECT vlm_caption_explicit FROM system_default_models WHERE singleton")):
        raise DocumentWorkerError("VLM_CAPTION_MODEL_UNAVAILABLE")
    rows = (await db.execute(text("""
        SELECT r.*
          FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
         WHERE r.capability='vlm_caption' AND r.enabled AND r.visible AND i.enabled AND i.visible
           AND (CAST(:mid AS uuid) IS NULL OR r.id=:mid)
         ORDER BY r.is_default DESC, r.id
    """), {"mid": selected})).mappings().all()
    from app.services.document_management import eligible_execution_rows
    rows = await eligible_execution_rows(rows, db=db)
    if not rows:
        raise DocumentWorkerError("VLM_CAPTION_MODEL_UNAVAILABLE")
    if len(rows) > 1 and (not rows[0]["is_default"] or rows[1]["is_default"]):
        raise DocumentWorkerError("VLM_CAPTION_MODEL_AMBIGUOUS")
    return rows[0]


def caption_revision(row):
    metadata = row["model_metadata"] or {}
    version = metadata.get("model_revision") or metadata.get("revision") or metadata.get("version")
    if isinstance(version, str) and version.strip().lower() not in {"", "latest", "unknown", "provider_managed_unpinned"}:
        return version
    return version if type(version) is int and version > 0 else None


def caption_parameters(model, options):
    """Use the verified provider adapter for explicit options. Preserve the old implicit wire."""
    from app.services import chat_gateway

    wire = dict(temperature=options.temperature, max_tokens=options.max_tokens)
    if options.thinking is not None:
        chat_gateway.validate_options(model, options)
        chat_gateway.apply_thinking_wire(wire, model.adapter, options.thinking)
        wire["stream"] = options.streaming
    elif model.provider == "cloud":
        wire["enable_thinking"] = False
    return wire


def caption_identity(row, endpoint, source, cleaned, prompt, language, images, *,
                     implementation="vlm-caption-v3", parameters=None, adapter=None):
    # Keep the pre-option 512 digest byte-identical. The implicit cloud flag was
    # already determined by provider_id. Explicit settings include the actual wire.
    params = dict(parameters) if parameters is not None else dict(
        temperature=structure_bundle.CAPTION_TEMPERATURE, max_tokens=structure_bundle.LEGACY_VLM_MAX_TOKENS)
    if adapter is not None:
        params["adapter"] = adapter
    elif row["provider_id"] == "cloud":
        params.pop("enable_thinking", None)
    params["implementation"] = implementation
    identity = [str(row["id"]), str(row["identity_id"]), row["provider_id"], row["api_model_name"],
                caption_revision(row), endpoint, str(source), cleaned, prompt, language,
                images, params]
    return sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

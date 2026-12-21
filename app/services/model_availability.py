"""Unified model lifecycle availability preflight and disable-impact analysis.

Enforces clear separation between:
- Enabled  (enabled=True,  visible=True):  usable for new selections and existing bindings.
- Hidden   (enabled=True,  visible=False): hidden from normal pickers, existing bindings keep working.
- Disabled (enabled=False):                globally forbidden across new tasks and existing KBs.

Never mutates historical bindings, fingerprints, indexes, or vector spaces.
"""
from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import text

from app.services.model_registry import (
    ModelError,
    describe_providers,
    fingerprint,
    provider_model,
)


class DirectoryError(ModelError):
    def __init__(self, code: str, status: int = 409):
        super().__init__(code)
        self.status = status


class ModelUnavailableError(DirectoryError):
    """Structured fail-closed error raised before any external provider call."""

    def __init__(
        self,
        code: str,
        *,
        model_id: UUID | str | None,
        provider_id: str | None,
        capability: str,
        affected_operation: str,
        recovery_action: str | None = None,
        message: str | None = None,
        status: int = 409,
        provider_error: str | None = None,
    ):
        super().__init__(code, status=status)
        self.code = code
        self.model_id = str(model_id) if model_id is not None else None
        self.provider_id = provider_id
        self.capability = capability
        self.affected_operation = affected_operation
        self.recovery_action = recovery_action or recovery_action_for(code, capability, affected_operation)
        self.provider_error = provider_error
        self.message = message or unavailable_message(
            code, capability=capability, affected_operation=affected_operation, provider_id=provider_id,
        )

    def to_detail(self) -> dict[str, Any]:
        detail: dict[str, Any] = {
            "code": self.code,
            "error_code": self.code,
            "model_id": self.model_id,
            "provider_id": self.provider_id,
            "capability": self.capability,
            "affected_operation": self.affected_operation,
            "recovery_action": self.recovery_action,
            "message": self.message,
        }
        if self.provider_error:
            detail["provider_error"] = self.provider_error
        return detail


class ModelDisableImpactChangedError(DirectoryError):
    """Raised when dependent KB/task state changed between preflight and disable commit."""

    def __init__(self, impact: dict[str, Any]):
        super().__init__("MODEL_DISABLE_IMPACT_CHANGED", status=409)
        self.code = "MODEL_DISABLE_IMPACT_CHANGED"
        self.impact = impact
        self.message = "停用影响预检后检测到依赖该模型的知识库或任务发生并发变更，请核对最新影响范围后重新确认。"

    def to_detail(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "error_code": self.code,
            "message": self.message,
            "impact": self.impact,
            "recovery_action": "refresh_disable_impact_and_reconfirm",
        }


_OPERATION_LABELS: dict[str, str] = {
    "upload_caption": "上传与图片解读",
    "recaption": "重新生成图片解读",
    "auto_index": "自动向量索引",
    "manual_index": "手动向量索引",
    "embedding_rebuild": "整库 Embedding 重建",
    "vector_search": "向量检索",
    "hybrid_search": "混合检索（RRF）",
    "rerank": "Reranker 重排",
    "kb_binding": "知识库模型绑定",
    "chat_default": "全局默认 Chat",
    "default_model_binding": "全局默认模型绑定",
    "model_use": "模型调用",
}

_CAPABILITY_LABELS: dict[str, str] = {
    "embedding": "Embedding",
    "reranker": "Reranker",
    "vlm_caption": "VLM Caption",
}


def recovery_action_for(code: str, capability: str, affected_operation: str) -> str:
    if code.startswith("PROVIDER_") or code == "CLOUD_PROVIDER_REQUIRES_HTTPS":
        return "enable_or_configure_provider"
    if code == "MODEL_VECTOR_IDENTITY_CONFLICT":
        return "register_new_model_identity_or_rebuild_kb"
    if code == "MODEL_VERIFICATION_REQUIRED":
        return "verify_model_in_model_center"
    if code == "MODEL_DISABLED":
        if capability == "embedding":
            if affected_operation in {"vector_search", "hybrid_search"}:
                return "re_enable_model_or_rebuild_kb_embedding_or_use_bm25"
            return "re_enable_model_or_rebuild_kb_embedding"
        if capability == "reranker":
            return "re_enable_model_or_switch_kb_reranker_or_use_rerank_mode_off"
        if capability == "vlm_caption":
            return "re_enable_model_or_select_another_vlm"
    return "check_model_center_and_provider_config"


def unavailable_message(
    code: str,
    *,
    capability: str,
    affected_operation: str,
    provider_id: str | None = None,
) -> str:
    op_label = _OPERATION_LABELS.get(affected_operation, affected_operation)
    cap_label = _CAPABILITY_LABELS.get(capability, capability)
    provider_suffix = f"（Provider: {provider_id}）" if provider_id else ""
    if code == "MODEL_DISABLED":
        if capability == "embedding":
            if affected_operation in {"vector_search", "hybrid_search"}:
                return (
                    f"该知识库绑定的 {cap_label} 模型已停用，已禁止执行{op_label}。"
                    "关键词 BM25 独立检索仍可使用；请在模型中心重新启用该模型，或通过整库安全重建切换模型。"
                )
            return f"该 {cap_label} 模型已停用，已禁止执行{op_label}。请在模型中心重新启用原模型，或切换至其他可用模型。"
        if capability == "reranker":
            return (
                f"该 {cap_label} 模型已停用，已禁止执行{op_label}。"
                "基础向量/BM25/混合检索仍可使用；请在模型中心重新启用，或更换/关闭知识库默认 Reranker。"
            )
        return f"该 {cap_label} 模型已停用，已禁止执行{op_label}。已完成的历史解读不受影响，请重新启用原模型或选择其他可用 VLM。"
    if code == "PROVIDER_DISABLED":
        return f"所属 Provider{provider_suffix}当前已禁用，无法执行{op_label}。请先在部署配置中启用该 Provider。"
    if code in {"PROVIDER_NOT_CONFIGURED", "PROVIDER_ENDPOINT_INVALID", "CLOUD_PROVIDER_REQUIRES_HTTPS"}:
        return f"所属 Provider{provider_suffix}配置无效或缺少凭据（{code}），无法执行{op_label}。请检查部署配置与 Secret。"
    if code == "MODEL_VERIFICATION_REQUIRED":
        return f"该 {cap_label} 模型尚未通过当前 Provider 配置的主动验证，无法执行{op_label}。请前往模型中心验证。"
    if code == "MODEL_VECTOR_IDENTITY_CONFLICT":
        return f"该 {cap_label} 模型存在向量维度身份冲突，已阻止{op_label}。"
    return f"该 {cap_label} 模型当前不可用（{code}），无法执行{op_label}。"


def model_policy_digest(model) -> str:
    return fingerprint({"provider": model.provider, "adapter": model.adapter, "endpoint": model.endpoint})


def verification_transport_digest(model) -> str:
    if model.provider_revision is not None:
        return fingerprint({"policy": model_policy_digest(model), "model": model.model,
                            "capability": model.purpose, "configuration": "managed"})
    return fingerprint({"policy": model_policy_digest(model), "model": model.model,
                        "capability": model.purpose, "credential": model.token.get_secret_value(),
                        "timeout_seconds": min(300, model.timeout_seconds)})


def capability_verification_digest(model) -> str:
    metadata = model.metadata or {}
    probe_config = {"model_revision": metadata.get("model_revision")}
    if model.purpose == "embedding":
        probe_config["vector_contract"] = metadata.get("vector_contract")
    elif model.purpose == "chat":
        supported = metadata.get("generation_parameters")
        parameters = {"max_tokens", "thinking"} if model.adapter == "deepseek_chat" else {"max_tokens"}
        probe_config["chat_parameters"] = sorted(parameters if supported is None else parameters.intersection(supported))
        probe_config["max_output_tokens"] = metadata.get("max_output_tokens", 384000)
    return fingerprint({"transport": verification_transport_digest(model), **probe_config})


def verification_is_current(row, model) -> bool:
    if row["verified_policy"] != model_policy_digest(model):
        return False
    checked_digest = (model.metadata or {}).get("capability_verification", {}).get("success_digest")
    if checked_digest is not None and checked_digest != capability_verification_digest(model):
        return False
    if model.purpose == "vlm_caption":
        from app.services.chat_gateway import supports_vision_input, vision_request_digest
        evidence = (model.metadata or {}).get("capability_verification", {})
        try:
            if (model.metadata or {}).get("legacy_vision_stale") or not supports_vision_input(model):
                return False
            # v2 legacy evidence retains its original contract. Only newly
            # verified requests have this additional, independently versioned digest.
            if "success_vision_request_digest" in evidence:
                version = evidence.get("vision_request_contract_version", 1)
                return (type(version) is int and version in (1, 2) and
                        evidence["success_vision_request_digest"] == vision_request_digest(model, request_version=version))
        except ModelError:
            return False
    return True


def is_legacy_unverified_v1_compat(row, snapshot: dict | None) -> bool:
    """Allow untouched pre-V4 historical V1 snapshots right after 0010->0012 migration.

    Any V2 binding/task (`registry_id` or `fingerprint_version == 2`), any previously
    verified model (`verified_at` is set), any failed verification, any user-created
    model, or any row explicitly disabled by an admin (`admin_disabled`) returns False
    so `enabled=False` is strictly enforced globally.
    """
    if snapshot is None:
        return False
    if snapshot.get("registry_id") or snapshot.get("fingerprint_version") == 2:
        return False
    metadata = row["model_metadata"] or {}
    if metadata.get("admin_disabled"):
        return False
    if row["semantic_conflict"]:
        return False
    return (
        row["verified_at"] is None
        and row["verification_status"] in {"legacy", "pending"}
        and row["origin"] in {"historical", "seed"}
    )


def is_row_disabled_for_locked_use(row, snapshot: dict | None = None) -> bool:
    if row.get("capability") == "vlm_caption" and (row.get("model_metadata") or {}).get("vision_removed"):
        return True
    if row["enabled"]:
        return False
    if is_legacy_unverified_v1_compat(row, snapshot):
        return False
    return True


def lifecycle_state_for_row(row, *, snapshot: dict | None = None) -> str:
    if row["enabled"]:
        return "enabled" if row["visible"] else "hidden"
    if is_legacy_unverified_v1_compat(row, snapshot):
        return "legacy"
    return "disabled"


def evaluate_model_row(
    settings,
    row,
    *,
    snapshot: dict | None = None,
    affected_operation: str = "model_use",
    allow_hidden: bool = True,
    dimension: int | None = None,
    check_policy: bool = True,
):
    """Enforce provider health, disabled status, verification, and visibility before provider calls."""
    metadata = row["model_metadata"] or {}
    effective_dim = metadata.get("dimension") if dimension is None else dimension
    try:
        model = provider_model(
            settings,
            row["provider_id"],
            row["capability"],
            row["api_model_name"],
            registry_id=row["id"],
            metadata=metadata,
            dimension=effective_dim,
        )
    except ModelError as exc:
        code = str(exc)
        status = 409 if code == "PROVIDER_DISABLED" else 503
        raise ModelUnavailableError(
            code,
            model_id=row["id"],
            provider_id=row["provider_id"],
            capability=row["capability"],
            affected_operation=affected_operation,
            status=status,
            provider_error=code,
        ) from None

    if row["semantic_conflict"]:
        raise ModelUnavailableError(
            "MODEL_VECTOR_IDENTITY_CONFLICT",
            model_id=row["id"],
            provider_id=row["provider_id"],
            capability=row["capability"],
            affected_operation=affected_operation,
            status=409,
        )

    if is_row_disabled_for_locked_use(row, snapshot):
        raise ModelUnavailableError(
            "MODEL_DISABLED",
            model_id=row["id"],
            provider_id=row["provider_id"],
            capability=row["capability"],
            affected_operation=affected_operation,
            status=409,
        )

    if not allow_hidden and not row["visible"]:
        raise DirectoryError("MODEL_NOT_SELECTABLE", 422)

    if check_policy and row["enabled"] and not verification_is_current(row, model):
        raise ModelUnavailableError(
            "MODEL_VERIFICATION_REQUIRED",
            model_id=row["id"],
            provider_id=row["provider_id"],
            capability=row["capability"],
            affected_operation=affected_operation,
            status=409,
        )
    return model


async def _table_exists(conn, name: str) -> bool:
    return bool((await conn.execute(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": f"public.{name}"})).scalar_one())


def _affected_capabilities(capability: str) -> tuple[list[str], list[str]]:
    if capability == "chat":
        return (["chat", "agent_node"], [])
    if capability == "embedding":
        return (
            ["vector_search", "hybrid_search", "manual_index", "auto_index", "embedding_rebuild"],
            ["keyword_bm25_search", "historical_vectors_and_indexes", "existing_documents_and_chunks"],
        )
    if capability == "reranker":
        return (
            ["rerank"],
            ["vector_search", "keyword_bm25_search", "hybrid_search", "historical_vectors_and_indexes"],
        )
    return (
        ["new_caption", "recaption"],
        ["existing_captions_and_markdown", "knowledge_base_retrieval", "vector_and_keyword_search"],
    )


def _impact_warnings(capability: str, counts: dict[str, int], *, is_default: bool) -> list[str]:
    warnings: list[str] = []
    if is_default:
        warnings.append("该模型当前为默认模型，停用后将自动清除默认标记（不影响已有知识库绑定）。")
    if capability == "embedding":
        warnings.append("停用后，已有向量索引可能无法生成查询向量（Query），不会自动切换到其他模型。")
        if counts["bound_knowledge_bases"]:
            warnings.append(
                f"已绑定该模型的 {counts['bound_knowledge_bases']} 个知识库将无法执行向量检索（Vector）与混合检索（Hybrid/RRF），"
                "也无法创建新索引或重建；关键词 BM25 独立检索仍可使用，历史向量和索引不会被删除。"
            )
        if counts["active_index_jobs"] or counts["active_rebuild_jobs"] or counts["pending_auto_index_requests"]:
            warnings.append("排队或执行中的索引/重建任务将在安全阶段边界停止并标记失败（不会自动无限重试），重新启用后可手动重试。")
    elif capability == "reranker":
        if counts["bound_knowledge_bases"]:
            warnings.append(
                f"已绑定该 Reranker 的 {counts['bound_knowledge_bases']} 个知识库将禁止调用该重排模型；"
                "基础 Vector / BM25 / Hybrid 检索仍可用，采用无重排检索时界面将明确标注降级状态。"
            )
        if counts["active_rebuild_jobs"]:
            warnings.append(f"有 {counts['active_rebuild_jobs']} 个活动整库重建计划引用该 Reranker，发布前将被阻止。")
    elif capability == "vlm_caption":
        warnings.append("停用后将禁止新的 PDF 图片解读（Caption）与重新生成图片解读（RECAPTION）；已完成的历史解读与知识库检索不受影响。")
        if counts["active_processing_runs"]:
            warnings.append(
                f"有 {counts['active_processing_runs']} 个排队或运行中的文档处理任务使用该 VLM，将在安全阶段边界中止（保留已完成检查点，不自动无限重试）。"
            )
    return warnings


async def _resource_references(conn, row):
    """Include historical V5 snapshots, independently of publication and run state."""
    counts = dict(documents=0, embedding_builds=0, index_versions=0)
    if row["capability"] not in {"vlm_caption", "embedding"} or not await _table_exists(conn, "v5_runs"):
        return counts
    if row["capability"] == "vlm_caption":
        counts["documents"] = (await conn.execute(text("""
            SELECT count(DISTINCT doc_id) FROM (
                SELECT doc_id FROM v5_runs WHERE snapshot #>> '{vision,model,registry_id}' = :mid
                    OR snapshot->>'vlm_model_id' = :mid
                UNION ALL
                SELECT d.processing_doc_id FROM v5_document_processing_entries e
                JOIN v5_documents d USING(document_id) WHERE e.details->>'vlm_model_id' = :mid
            ) AS linked
        """), {"mid": str(row["id"])})).scalar_one()
        return counts
    if not await _table_exists(conn, "v5_index_version_resources"):
        return counts

    # Compute contracts may use a shared protocol identifier instead of a registry UUID.
    # Scope those aliases by both provider and model. A dimension never identifies a model.
    provider, model = row["provider_id"], row["api_model_name"]
    identity = (row.get("model_metadata") or {}).get("embedding_identity")
    if provider in {"cloud", "siliconflow"} and model == "Qwen/Qwen3-Embedding-8B":
        provider = "siliconflow"
        identity = identity or "siliconflow/provider-managed"
    elif provider == "local" and model == "counter" and identity == "mock:sha256:1":
        provider = "cdp.local.mock"
    return dict((await conn.execute(text("""
        WITH snapshots AS (
            SELECT d.processing_doc_id AS doc_id, NULL::uuid AS embedding_id,
                   jsonb_build_object('registry_id', entry #>> '{extra_options,registry_model_id}') AS m
              FROM v5_document_processing_entries e JOIN v5_documents d USING(document_id)
              CROSS JOIN LATERAL jsonb_array_elements(CASE
                WHEN jsonb_typeof(e.details->'embedding_snapshot')='array'
                THEN e.details->'embedding_snapshot' ELSE '[]'::jsonb END) entry
            UNION ALL
            SELECT doc_id, NULL::uuid AS embedding_id, snapshot #> '{compute,model}' AS m
              FROM v5_runs WHERE snapshot #>> '{compute,kind}' = 'embedding'
            UNION ALL
            SELECT e.doc_id, e.embedding_id, a.snapshot #> '{compute,model}'
              FROM v5_embeddings e JOIN v5_artifacts a
                ON a.artifact_id=e.embedding_id AND a.doc_id=e.doc_id
        ), matched AS (
            SELECT doc_id, embedding_id FROM snapshots
             WHERE m->>'registry_id' = :mid OR
                   (m->>'registry_id' = :identity AND m->>'provider' = :provider AND m->>'model' = :model)
        ), versions AS (
            SELECT r.index_version_id FROM v5_index_version_resources r JOIN matched USING(embedding_id)
            UNION
            SELECT i.index_id FROM v5_index_versions i JOIN matched USING(embedding_id)
        )
        SELECT count(DISTINCT doc_id) AS documents, count(DISTINCT embedding_id) AS embedding_builds,
               (SELECT count(*) FROM versions) AS index_versions FROM matched
    """), {"mid": str(row["id"]), "identity": identity or str(row["id"]),
           "provider": provider, "model": model})).mappings().one())


async def compute_disable_impact(conn, row) -> dict[str, Any]:
    """Read-only impact analysis used by both disable preflight and in-lock race detection."""
    mid = str(row["id"])
    provider = row["provider_id"]
    model_name = row["api_model_name"]
    capability = row["capability"]
    params = {"id": row["id"], "mid": mid, "provider": provider, "model": model_name, "capability": capability}

    bound_kbs: list[dict[str, Any]] = []
    bound_kb_ids: list[str] = []
    active_index_ids: list[str] = []
    active_run_ids: list[str] = []
    processing_runs_total = 0
    failed_processing_runs = 0
    completed_processing_runs = 0
    queued_index_job_ids: list[str] = []
    running_index_job_ids: list[str] = []
    active_rebuild_ids: list[str] = []
    pending_auto_index_keys: list[str] = []

    has_kb_embed = await _table_exists(conn, "knowledge_base_embedding_configs")
    has_kb_rerank = await _table_exists(conn, "knowledge_base_reranker_bindings")
    has_indexes = await _table_exists(conn, "knowledge_base_vector_indexes")
    has_index_cfg = await _table_exists(conn, "vector_index_model_configs")
    has_run_cfg = await _table_exists(conn, "processing_run_model_configs")
    has_index_jobs = await _table_exists(conn, "vector_index_jobs")
    has_rebuilds = await _table_exists(conn, "knowledge_base_embedding_rebuilds")
    has_auto_index = await _table_exists(conn, "auto_index_requests")

    if capability == "embedding" and has_kb_embed:
        kb_rows = (await conn.execute(text("""
            SELECT kb.id, kb.name, kb.status
            FROM knowledge_base_embedding_configs b
            JOIN knowledge_bases kb ON kb.id = b.kb_id
            WHERE b.config->>'registry_id' = :mid
               OR (b.config->>'provider' = :provider AND b.config->>'model' = :model)
            ORDER BY kb.id
        """), params)).mappings().all()
        bound_kbs = [{"id": str(r["id"]), "name": r["name"], "status": r["status"]} for r in kb_rows]
        bound_kb_ids = [item["id"] for item in bound_kbs]

    elif capability == "reranker" and has_kb_rerank:
        kb_rows = (await conn.execute(text("""
            SELECT kb.id, kb.name, kb.status
            FROM knowledge_base_reranker_bindings r
            JOIN knowledge_bases kb ON kb.id = r.kb_id
            WHERE r.model_id = :id
            ORDER BY kb.id
        """), params)).mappings().all()
        bound_kbs = [{"id": str(r["id"]), "name": r["name"], "status": r["status"]} for r in kb_rows]
        bound_kb_ids = [item["id"] for item in bound_kbs]

    if capability == "embedding" and has_indexes:
        if has_index_cfg:
            binding_join = (
                "LEFT JOIN knowledge_base_embedding_configs b ON b.kb_id = x.knowledge_base_id"
                if has_kb_embed else ""
            )
            binding_filter = (
                "AND (b.config IS NULL OR c.config IS NULL OR c.config->>'fingerprint' = b.config->>'fingerprint')"
                if has_kb_embed else ""
            )
            idx_rows = (await conn.execute(text(f"""
                SELECT x.id
                FROM knowledge_base_vector_indexes x
                JOIN knowledge_base_documents kbd
                  ON kbd.kb_id = x.knowledge_base_id AND kbd.document_id = x.document_id
                LEFT JOIN vector_index_model_configs c ON c.index_id = x.id
                {binding_join}
                WHERE x.status = 'ready'
                  {binding_filter}
                  AND (
                      c.config->>'registry_id' = :mid
                      OR (c.config->>'provider' = :provider AND c.config->>'model' = :model)
                      OR (c.config IS NULL AND :provider = 'local' AND x.embedding_model = :model)
                  )
                ORDER BY x.id
            """), params)).scalars().all()
        else:
            idx_rows = (await conn.execute(text("""
                SELECT x.id
                FROM knowledge_base_vector_indexes x
                JOIN knowledge_base_documents kbd
                  ON kbd.kb_id = x.knowledge_base_id AND kbd.document_id = x.document_id
                WHERE x.status = 'ready' AND :provider = 'local' AND x.embedding_model = :model
                ORDER BY x.id
            """), params)).scalars().all()
        active_index_ids = [str(item) for item in idx_rows]

    if capability == "vlm_caption" and has_run_cfg:
        run_rows = (await conn.execute(text("""
            SELECT r.id, r.status, r.document_id
            FROM processing_runs r
            JOIN processing_run_model_configs mc ON mc.run_id = r.id
            WHERE mc.config->>'registry_id' = :mid
               OR (mc.config->>'provider' = :provider
                   AND mc.config->>'model' = :model
                   AND COALESCE(mc.config->>'purpose', 'vlm_caption') = 'vlm_caption')
            ORDER BY r.id
        """), params)).mappings().all()
        processing_runs_total = len(run_rows)
        for item in run_rows:
            status = item["status"]
            if status in {"queued", "running"}:
                active_run_ids.append(str(item["id"]))
            elif status == "completed":
                completed_processing_runs += 1
            elif status in {"failed", "interrupted"}:
                failed_processing_runs += 1

    if capability == "embedding" and has_index_jobs:
        job_rows = (await conn.execute(text("""
            SELECT id, status
            FROM vector_index_jobs
            WHERE status IN ('queued', 'running')
              AND (config->>'registry_id' = :mid
                   OR (config->>'provider' = :provider AND config->>'model' = :model))
            ORDER BY id
        """), params)).mappings().all()
        for item in job_rows:
            if item["status"] == "queued":
                queued_index_job_ids.append(str(item["id"]))
            else:
                running_index_job_ids.append(str(item["id"]))

    if has_rebuilds:
        if capability == "embedding":
            rebuild_rows = (await conn.execute(text("""
                SELECT id
                FROM knowledge_base_embedding_rebuilds
                WHERE status IN ('queued', 'running')
                  AND (config->>'registry_id' = :mid
                       OR (config->>'provider' = :provider AND config->>'model' = :model))
                ORDER BY id
            """), params)).scalars().all()
            active_rebuild_ids = [str(item) for item in rebuild_rows]
        elif capability == "reranker" and has_kb_rerank:
            rebuild_rows = (await conn.execute(text("""
                SELECT id
                FROM knowledge_base_embedding_rebuilds
                WHERE status IN ('queued', 'running')
                  AND retrieval_plan IS NOT NULL
                  AND COALESCE((retrieval_plan->>'change')::boolean, false) = true
                  AND (retrieval_plan->'model'->>'registry_id' = :mid
                       OR (retrieval_plan->'model'->>'provider' = :provider
                           AND retrieval_plan->'model'->>'model' = :model))
                ORDER BY id
            """), params)).scalars().all()
            active_rebuild_ids = [str(item) for item in rebuild_rows]

    if has_auto_index:
        if capability == "embedding" and has_kb_embed:
            auto_rows = (await conn.execute(text("""
                SELECT a.kb_id, a.run_id
                FROM auto_index_requests a
                JOIN knowledge_base_embedding_configs b ON b.kb_id = a.kb_id
                WHERE a.status IN ('pending', 'waiting')
                  AND (b.config->>'registry_id' = :mid
                       OR (b.config->>'provider' = :provider AND b.config->>'model' = :model))
                ORDER BY a.kb_id, a.run_id
            """), params)).mappings().all()
            pending_auto_index_keys = [f"{r['kb_id']}:{r['run_id']}" for r in auto_rows]
        elif capability == "vlm_caption" and has_run_cfg:
            auto_rows = (await conn.execute(text("""
                SELECT a.kb_id, a.run_id
                FROM auto_index_requests a
                JOIN processing_runs r ON r.id = a.run_id
                JOIN processing_run_model_configs mc ON mc.run_id = r.id
                WHERE a.status IN ('pending', 'waiting')
                  AND r.status IN ('queued', 'running')
                  AND (mc.config->>'registry_id' = :mid
                       OR (mc.config->>'provider' = :provider AND mc.config->>'model' = :model))
                ORDER BY a.kb_id, a.run_id
            """), params)).mappings().all()
            pending_auto_index_keys = [f"{r['kb_id']}:{r['run_id']}" for r in auto_rows]

    references = await _resource_references(conn, row)
    if capability == "vlm_caption" and has_run_cfg:
        references["documents"] += len({r["document_id"] for r in run_rows if r["document_id"]})
    if capability == "embedding" and has_indexes and has_index_cfg:
        # Legacy vector indexes can outlive their KB attachment. They still own
        # a document and a frozen model configuration even when no longer ready.
        references["documents"] += (await conn.execute(text("""
            SELECT count(DISTINCT x.document_id)
            FROM knowledge_base_vector_indexes x
            JOIN vector_index_model_configs c ON c.index_id=x.id
            WHERE c.config->>'registry_id' = :mid OR
                (c.config->>'registry_id' IS NULL AND c.config->>'provider' = :provider
                 AND c.config->>'model' = :model)
        """), params)).scalar_one()
    references["historical_index_jobs"] = 0
    references["historical_rebuilds"] = 0
    if capability == "embedding" and has_index_jobs:
        references["historical_index_jobs"] = (await conn.execute(text("""
            SELECT count(*) FROM vector_index_jobs
            WHERE status NOT IN ('queued','running') AND config->>'registry_id' = :mid
        """), params)).scalar_one()
    if has_rebuilds and (capability == "embedding" or (capability == "reranker" and has_kb_rerank)):
        snapshot = "config" if capability == "embedding" else "retrieval_plan->'model'"
        references["historical_rebuilds"] = (await conn.execute(text(f"""
            SELECT count(*) FROM knowledge_base_embedding_rebuilds
            WHERE status NOT IN ('queued','running') AND {snapshot}->>'registry_id' = :mid
        """), params)).scalar_one()
    counts = {
        **references,
        "bound_knowledge_bases": len(bound_kb_ids),
        "active_vector_indexes": len(active_index_ids),
        "processing_runs_total": processing_runs_total,
        "active_processing_runs": len(active_run_ids),
        "failed_processing_runs": failed_processing_runs,
        "completed_processing_runs": completed_processing_runs,
        "queued_index_jobs": len(queued_index_job_ids),
        "running_index_jobs": len(running_index_job_ids),
        "active_index_jobs": len(queued_index_job_ids) + len(running_index_job_ids),
        "active_rebuild_jobs": len(active_rebuild_ids),
        "pending_auto_index_requests": len(pending_auto_index_keys),
        "other_dependent_tasks": len(pending_auto_index_keys),
    }

    global_default_slots: list[str] = []
    if await _table_exists(conn, "system_default_models"):
        drow = (
            await conn.execute(text("SELECT * FROM system_default_models WHERE singleton"))
        ).mappings().one_or_none()
        if drow is not None:
            if drow["chat_model_id"] == row["id"]:
                global_default_slots.append("chat")
            if drow["vlm_caption_model_id"] == row["id"]:
                global_default_slots.append("vlm_caption")
            if drow["kb_embedding_model_id"] == row["id"]:
                global_default_slots.append("kb_embedding")
            if drow["kb_reranker_model_id"] == row["id"]:
                global_default_slots.append("kb_reranker")

    impact_digest = fingerprint({
        "model_id": mid,
        "row_version": int(row["row_version"]),
        "bound_kb_ids": sorted(bound_kb_ids),
        "active_index_ids": sorted(active_index_ids),
        "active_run_ids": sorted(active_run_ids),
        "queued_index_job_ids": sorted(queued_index_job_ids),
        "running_index_job_ids": sorted(running_index_job_ids),
        "active_rebuild_ids": sorted(active_rebuild_ids),
        "pending_auto_index_keys": sorted(pending_auto_index_keys),
        "global_default_slots": sorted(global_default_slots),
        "references": references,
    })

    blocked, preserved = _affected_capabilities(capability)
    warnings = _impact_warnings(capability, counts, is_default=bool(row["is_default"]))
    if global_default_slots:
        slot_names = {
            "chat": "默认 Chat",
            "vlm_caption": "默认 VLM Caption",
            "kb_embedding": "知识库默认 Embedding",
            "kb_reranker": "知识库默认 Reranker",
        }
        joined = "、".join(slot_names.get(s, s) for s in global_default_slots)
        warnings.append(f"该模型当前被设为系统全局默认（{joined}）。请先调整默认绑定，或确认停用后该绑定将不可用，系统不会自动切换至其他模型。")
    return {
        "dry_run": True,
        "model_id": mid,
        "provider_id": provider,
        "api_model_name": model_name,
        "display_name": row["display_name"],
        "capability": capability,
        "currently_enabled": bool(row["enabled"]),
        "visible": bool(row["visible"]),
        "is_default": bool(row["is_default"]),
        "global_default_slots": global_default_slots,
        "row_version": int(row["row_version"]),
        "impact_digest": impact_digest,
        "counts": counts,
        "bound_knowledge_bases": bound_kbs[:20],
        "blocked_capabilities": blocked,
        "preserved_capabilities": preserved,
        "warnings": warnings,
    }


async def evaluate_kb_availability(
    conn,
    settings,
    *,
    binding: dict | None,
    embedding_row,
    reranker_binding: dict | None,
    reranker_row,
) -> dict[str, Any]:
    """Compute structured availability for a KB's bound Embedding and Reranker."""
    if binding is None:
        embed_status: dict[str, Any] = {
            "available": False,
            "code": "KB_EMBEDDING_NOT_BOUND",
            "lifecycle_state": "unbound",
            "model_id": None,
            "provider_id": None,
            "capability": "embedding",
            "provider_error": None,
            "recovery_action": "bind_kb_embedding_model",
            "message": "该知识库尚未绑定 Embedding 模型。",
        }
    elif embedding_row is not None:
        state = lifecycle_state_for_row(embedding_row, snapshot=binding)
        try:
            evaluate_model_row(
                settings,
                embedding_row,
                snapshot=binding,
                affected_operation="vector_search",
                allow_hidden=True,
                dimension=binding.get("dimension"),
            )
            embed_status = {
                "available": True,
                "code": None,
                "lifecycle_state": state,
                "model_id": str(embedding_row["id"]),
                "provider_id": embedding_row["provider_id"],
                "capability": "embedding",
                "provider_error": None,
                "recovery_action": None,
                "message": None,
            }
        except ModelUnavailableError as exc:
            embed_status = {
                "available": False,
                "code": exc.code,
                "lifecycle_state": state,
                "model_id": exc.model_id,
                "provider_id": exc.provider_id,
                "capability": "embedding",
                "provider_error": exc.provider_error,
                "recovery_action": exc.recovery_action,
                "message": exc.message,
            }
    else:
        # Unreconciled legacy V1 binding outside model_registry: check provider health.
        provider_err = None
        try:
            provider_model(settings, binding["provider"], "embedding", binding["model"], dimension=binding.get("dimension"))
        except ModelError as exc:
            provider_err = str(exc)
        embed_status = {
            "available": provider_err is None,
            "code": provider_err,
            "lifecycle_state": "legacy",
            "model_id": binding.get("registry_id"),
            "provider_id": binding["provider"],
            "capability": "embedding",
            "provider_error": provider_err,
            "recovery_action": recovery_action_for(provider_err, "embedding", "vector_search") if provider_err else None,
            "message": (
                unavailable_message(provider_err, capability="embedding", affected_operation="vector_search",
                                    provider_id=binding["provider"])
                if provider_err else None
            ),
        }

    if not reranker_binding or reranker_binding.get("model_id") is None:
        ranker_status: dict[str, Any] = {
            "available": False,
            "code": None,
            "lifecycle_state": "off",
            "model_id": None,
            "provider_id": binding["provider"] if binding else None,
            "capability": "reranker",
            "provider_error": None,
            "recovery_action": None,
            "message": None,
        }
    elif reranker_row is not None:
        r_state = lifecycle_state_for_row(reranker_row, snapshot=None)
        try:
            evaluate_model_row(
                settings,
                reranker_row,
                snapshot=None,
                affected_operation="rerank",
                allow_hidden=True,
            )
            ranker_status = {
                "available": True,
                "code": None,
                "lifecycle_state": r_state,
                "model_id": str(reranker_row["id"]),
                "provider_id": reranker_row["provider_id"],
                "capability": "reranker",
                "provider_error": None,
                "recovery_action": None,
                "message": None,
            }
        except ModelUnavailableError as exc:
            ranker_status = {
                "available": False,
                "code": exc.code,
                "lifecycle_state": r_state,
                "model_id": exc.model_id,
                "provider_id": exc.provider_id,
                "capability": "reranker",
                "provider_error": exc.provider_error,
                "recovery_action": exc.recovery_action,
                "message": exc.message,
            }
    else:
        ranker_status = {
            "available": False,
            "code": "MODEL_NOT_FOUND",
            "lifecycle_state": "disabled",
            "model_id": str(reranker_binding["model_id"]),
            "provider_id": binding["provider"] if binding else None,
            "capability": "reranker",
            "provider_error": None,
            "recovery_action": "re_enable_model_or_switch_kb_reranker_or_use_rerank_mode_off",
            "message": "知识库绑定的 Reranker 记录不存在。",
        }

    return {
        "embedding": embed_status,
        "reranker": ranker_status,
        "operations": {
            "vector_search": bool(embed_status["available"]),
            "hybrid_search": bool(embed_status["available"]),
            "keyword_search": True,
            "rerank": bool(ranker_status["available"]),
            "indexing": bool(embed_status["available"]),
        },
    }


async def provider_binding_diagnostics(conn, settings) -> dict[str, dict[str, Any]]:
    """Inspect all providers' models and KB bindings so unavailable providers report exact impact."""
    providers = describe_providers(settings)
    has_registry = await _table_exists(conn, "model_registry")
    has_kb_embed = await _table_exists(conn, "knowledge_base_embedding_configs")
    has_kb_rerank = await _table_exists(conn, "knowledge_base_reranker_bindings")

    models_by_provider: dict[str, list[dict[str, Any]]] = {pid: [] for pid in providers}
    kb_counts: dict[str, set[str]] = {pid: set() for pid in providers}

    identities = {pid: set() for pid in providers}
    if has_registry:
        rows = (await conn.execute(text("""
            SELECT id, identity_id, provider_id, capability, api_model_name, display_name, enabled, visible
            FROM model_registry
            ORDER BY provider_id, capability, display_name
        """))).mappings().all()
        for row in rows:
            pid = row["provider_id"]
            if pid in models_by_provider:
                identities[pid].add(row.get("identity_id") or row["id"])
                models_by_provider[pid].append({
                    "id": str(row["id"]),
                    "capability": row["capability"],
                    "api_model_name": row["api_model_name"],
                    "display_name": row["display_name"],
                    "enabled": bool(row["enabled"]),
                    "visible": bool(row["visible"]),
                })

    if has_kb_embed:
        rows = (await conn.execute(text("""
            SELECT kb_id, config->>'provider' AS provider_id FROM knowledge_base_embedding_configs
        """))).mappings().all()
        for row in rows:
            pid = row["provider_id"]
            if pid in kb_counts:
                kb_counts[pid].add(str(row["kb_id"]))

    if has_kb_rerank and has_registry:
        rows = (await conn.execute(text("""
            SELECT b.kb_id, m.provider_id
            FROM knowledge_base_reranker_bindings b
            JOIN model_registry m ON m.id = b.model_id
        """))).mappings().all()
        for row in rows:
            pid = row["provider_id"]
            if pid in kb_counts:
                kb_counts[pid].add(str(row["kb_id"]))

    diagnostics: dict[str, dict[str, Any]] = {}
    for pid, info in providers.items():
        readiness: dict[str, str] = {}
        errors: list[str] = []
        for purpose in info["capabilities"]:
            try:
                provider_model(settings, pid, purpose, "")
            except ModelError as exc:
                err = str(exc)
                readiness[purpose] = err
                if err not in errors:
                    errors.append(err)
            else:
                readiness[purpose] = "configured"
        available = bool(info["enabled"]) and not errors
        provider_models = models_by_provider.get(pid, [])
        diagnostics[pid] = {
            "capability_status": readiness,
            "available": available,
            "errors": errors,
            "registered_models_count": len(identities[pid]),
            "bound_knowledge_bases_count": len(kb_counts.get(pid, set())),
            "affected_models": [] if available else provider_models,
        }
    return diagnostics

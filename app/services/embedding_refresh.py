"""Create idempotent, Task-Center-visible incremental Embedding Refresh runs."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import text

from app.services.document_access import DocumentAccessService
from app.services.document_management import historical_chunkers
from app.services.document_stages import DocumentStage
from app.services.embedding_freshness import document_embedding_freshness
from app.services.embedding_profile import load_embedding_profile_catalog
from app.services.multi_implementation_retrieval import RetrievalUnavailable
from app.services.task_center import TaskCenterService


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EmbeddingRefreshService:
    def __init__(self, api):
        self.api = api
        self.db = api.db

    async def _active_run(self, document_id: UUID) -> dict[str, Any] | None:
        row = (await self.db.execute(text("""
            SELECT j.job_id,e.details
              FROM v5_document_update_jobs j
              JOIN v5_document_processing_entries e ON e.entry_id=j.entry_id
             WHERE j.document_id=:doc AND j.state IN ('queued','running')
               AND j.run_kind<>'document_ai'
             ORDER BY j.created_at DESC
             LIMIT 1
        """), {"doc": document_id})).mappings().one_or_none()
        return dict(row) if row is not None else None

    async def _parent_job(
        self, document_id: UUID, source_version_id: UUID,
    ) -> tuple[UUID | None, int | None]:
        row = (await self.db.execute(text("""
            SELECT job_id,run_number
              FROM v5_document_update_jobs
             WHERE document_id=:doc AND source_version_id=:sv
               AND state='succeeded' AND run_kind<>'document_ai'
             ORDER BY
               CASE WHEN target_stage='PUBLISHED' THEN 0 ELSE 1 END,
               run_number DESC,created_at DESC
             LIMIT 1
        """), {"doc": document_id, "sv": source_version_id})).mappings().one_or_none()
        if row is None:
            return None, None
        return row["job_id"], int(row["run_number"])

    async def start(
        self, document_id: UUID, *, kb_id: UUID | None,
    ) -> dict[str, Any]:
        access = DocumentAccessService(self.api)
        task_center = TaskCenterService(self.api)

        async with self.api.transaction():
            doc, _context = await access.resolve_document_context(
                document_id, kb_id, action="manage",
            )
            source_version_id = doc["current_source_version_id"]
            if source_version_id is None:
                raise RetrievalUnavailable(
                    "SOURCE_VERSION_MISSING",
                    "当前 Document 没有可更新的有效版本",
                    status=409,
                )
            chain_row, is_sa = await task_center._require_chain_access(
                document_id, source_version_id, lock=True,
            )
            if not await access.can_manage_all_active_kbs(document_id):
                raise RetrievalUnavailable(
                    "PUBLISH_PERMISSION_INSUFFICIENT",
                    "需要拥有该文档全部关联知识库的管理权限才能更新 Embedding",
                    status=403,
                )

            active = await self._active_run(document_id)
            if active is not None:
                details = active["details"] if isinstance(active["details"], dict) else {}
                if details.get("purpose") == "embedding_refresh":
                    run_detail = await task_center.get_run_detail(active["job_id"])
                    return {
                        "action": "already_running",
                        "run": run_detail["run"],
                        "target_profile": details.get("refresh", {}).get("target_profile"),
                        "missing_build_count": int(
                            details.get("refresh", {}).get("pending_builds") or 0
                        ),
                        "total_build_count": int(
                            details.get("refresh", {}).get("total_builds") or 0
                        ),
                        "message": "该 Document 已有进行中的 Embedding 更新任务。",
                    }
                raise RetrievalUnavailable(
                    "ACTIVE_RUN_ALREADY_EXISTS",
                    "该 Document 已有其他进行中的处理任务",
                    status=409,
                )

            catalog = await load_embedding_profile_catalog(self.db)
            profile = catalog.default_profile
            if profile is None:
                raise RetrievalUnavailable(
                    catalog.default_error or "DEFAULT_EMBEDDING_PROFILE_UNAVAILABLE",
                    "当前没有唯一可用的默认 Embedding Profile",
                    status=409,
                )
            strategy_names = {
                item.strategy_id: item.display_name
                for item in historical_chunkers()
            }
            freshness = await document_embedding_freshness(
                self.db,
                document_id=document_id,
                catalog=catalog,
                strategy_names=strategy_names,
            )
            if freshness.status == "NO_CHUNK_BUILD":
                raise RetrievalUnavailable(
                    "NO_CHUNK_BUILD",
                    "当前 Document 尚无可用 ChunkBuild，无法只更新 Embedding",
                    status=409,
                )
            if freshness.status == "CURRENT":
                return {
                    "action": "already_current",
                    "run": None,
                    "target_profile": profile.public(is_default=True),
                    "missing_build_count": 0,
                    "total_build_count": freshness.effective_build_count,
                    "message": "当前默认 Embedding Profile 已覆盖全部有效 ChunkBuild。",
                }

            total = len(freshness.builds)
            pending = [item for item in freshness.builds if not item.covered]
            ready_count = total - len(pending)
            parent_job_id, parent_run_number = await self._parent_job(
                document_id, source_version_id,
            )
            build_plan = []
            for item in freshness.builds:
                build_plan.append({
                    "build_id": str(item.build_id),
                    "build_code": item.build_code,
                    "label": item.label,
                    "strategy_id": item.strategy_id,
                    "strategy_revision": item.strategy_revision,
                    "chunk_count": item.chunk_count,
                    "state": "ready" if item.covered else "pending",
                    "embedding_id": (
                        str(item.embedding_id) if item.embedding_id else None
                    ),
                    "stored_object_id": (
                        str(item.stored_object_id)
                        if item.stored_object_id else None
                    ),
                    "embedding_ready": item.embedding_ready,
                    "dense_ready": item.dense_ready,
                    "current_ready": item.current_ready,
                    "reason": item.reason,
                })
            refresh = {
                "target_profile_key": profile.key,
                "target_profile": profile.public(is_default=True),
                "total_builds": total,
                "completed_builds": ready_count,
                "pending_builds": len(pending),
                "reused_builds": ready_count,
                "builds": build_plan,
                "parent_run_number": parent_run_number,
                "default_changed": False,
                "current_default_matches": True,
                "message": None,
                "updated_at": _now_iso(),
            }
            extra_details = {
                "purpose": "embedding_refresh",
                "refresh": refresh,
                "target_profile_key": profile.key,
                "parent_run_number": parent_run_number,
            }
            run_view = await task_center._create_run_record(
                chain_row=chain_row,
                run_kind="continue",
                parent_job_id=parent_job_id,
                start_stage=DocumentStage.EMBEDDING,
                target_stage=DocumentStage.PUBLISHED,
                force_rebuild=False,
                is_sa=is_sa,
                extra_details=extra_details,
                frozen_embeddings=[profile.computation()],
            )
            return {
                "action": "embedding_refresh",
                "run": run_view,
                "target_profile": profile.public(is_default=True),
                "missing_build_count": len(pending),
                "total_build_count": total,
                "message": (
                    f"已创建 Embedding 增量更新任务，仅补齐 {len(pending)} 个 ChunkBuild，"
                    "不会重新执行 MinerU、Markdown 或 Chunker。"
                ),
            }

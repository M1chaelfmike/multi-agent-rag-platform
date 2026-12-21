"""Offline lifecycle tests. No database, credentials or provider required."""
import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.services import canonical_model_deletion as deletion
from app.services import canonical_model_management as management
from app.services import model_availability as availability


@pytest.mark.parametrize("key", [
    "documents", "embedding_builds", "index_versions", "processing_runs_total",
    "historical_index_jobs", "historical_rebuilds",
])
def test_historical_reference_alone_prevents_deletion(monkeypatch, key):
    counts = dict.fromkeys(deletion.BLOCKING_COUNTS, 0)
    counts[key] = 1
    monkeypatch.setattr(deletion.directory, "disable_impact", AsyncMock(return_value={
        "counts": counts, "global_default_slots": [], "impact_digest": "d" * 64,
    }))
    row = {"id": uuid4(), "row_version": 1, "is_default": False}
    result = asyncio.run(deletion._impact(None, {"row_version": 1}, row, None))
    assert not result["can_delete"]
    assert result["blockers"] == {key: 1}


def test_embedding_preview_keeps_default_warning_and_detects_new_build(monkeypatch):
    row = dict(id=uuid4(), provider_id="cloud", api_model_name="Qwen/Qwen3-Embedding-8B",
               capability="embedding", row_version=7, enabled=True, visible=True,
               is_default=False, display_name="Embedding")
    monkeypatch.setattr(availability, "_table_exists", AsyncMock(side_effect=lambda _, name:
        name in {"system_default_models", "v5_runs", "v5_index_version_resources"}))
    result = MagicMock()
    result.mappings.return_value.one.return_value = dict(documents=2, embedding_builds=3, index_versions=4)
    result.mappings.return_value.one_or_none.return_value = dict(
        chat_model_id=None, vlm_caption_model_id=None, kb_embedding_model_id=row["id"], kb_reranker_model_id=None)
    conn = MagicMock(execute=AsyncMock(return_value=result))
    impact = asyncio.run(availability.compute_disable_impact(conn, row))
    query, params = conn.execute.await_args_list[0].args
    assert "count(DISTINCT embedding_id)" in str(query)
    assert params["provider"] == "siliconflow"
    assert params["identity"] == "siliconflow/provider-managed"
    assert impact["global_default_slots"] == ["kb_embedding"]
    assert any("Query" in message for message in impact["warnings"])
    assert any("默认绑定" in message for message in impact["warnings"])
    result.mappings.return_value.one.return_value["embedding_builds"] += 1
    changed = asyncio.run(availability.compute_disable_impact(conn, row))
    assert changed["impact_digest"] != impact["impact_digest"]


def test_identity_profiles_and_workflows_keep_independent_counts(monkeypatch):
    row = dict(id=uuid4(), identity_id=uuid4(), capability="chat")
    monkeypatch.setattr(management.directory, "get_model", AsyncMock(return_value=row))
    monkeypatch.setattr(management.directory, "disable_impact", AsyncMock(return_value={
        "counts": {"documents": 7, "agent_node_profiles": 3}, "impact_digest": "a" * 64,
    }))
    result = MagicMock()
    result.scalar_one.return_value = 2
    conn = MagicMock(execute=AsyncMock(return_value=result))
    impact = asyncio.run(management.lifecycle_impact(conn, row["id"]))
    assert impact["references"] == dict(documents=7, profiles=3, workflows=2)
    assert impact["impact_digest"] == "a" * 64
    assert conn.execute.await_args.args[1] == {"identity": row["identity_id"]}


def test_detached_legacy_document_remains_a_reference(monkeypatch):
    row = dict(id=uuid4(), provider_id="local", api_model_name="legacy", capability="embedding",
               row_version=3, enabled=False, visible=True, is_default=False, display_name="Legacy")
    monkeypatch.setattr(availability, "_table_exists", AsyncMock(side_effect=lambda _, name:
        name in {"knowledge_base_vector_indexes", "vector_index_model_configs"}))
    result = MagicMock()
    result.scalars.return_value.all.return_value = []
    result.scalar_one.return_value = 2
    conn = MagicMock(execute=AsyncMock(return_value=result))
    impact = asyncio.run(availability.compute_disable_impact(conn, row))
    assert impact["counts"]["active_vector_indexes"] == 0
    assert impact["counts"]["documents"] == 2
    query, params = conn.execute.await_args.args
    assert "count(DISTINCT x.document_id)" in str(query)
    assert "knowledge_base_documents" not in str(query)
    assert params["mid"] == str(row["id"])

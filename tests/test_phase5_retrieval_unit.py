"""Offline Phase 5 foundation tests: profile identity and request contracts."""
from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.v5_retrieval import (
    DocumentRetrievalSearchRequest,
    RetrievalConsoleSearchRequest,
)
from app.services import embedding_real_contract as provider_contract
from app.services import model_directory
from app.services.document_management import EmbeddingComputation, mock_embedding
from app.services.embedding_profile import (
    profile_from_computation,
    profile_from_compute,
)
from app.services.document_retrieval import _check_params
from app.services.multi_implementation_retrieval import (
    MockQueryEmbedding,
    RetrievalUnavailable,
)


@pytest.mark.asyncio
async def test_business_model_choices_exclude_failed_verification_and_private_fields(monkeypatch):
    model_id = uuid4()
    row = dict(id=model_id, display_name="Open", capability="embedding", is_default=True,
               model_metadata={"context_tokens": 512, "options": "internal"}, verification_error="internal")
    rows = [row, {**row, "id": uuid4(), "display_name": "Rejected"}]
    db = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(mappings=lambda: rows)))

    def eligible(settings, candidate):
        if candidate["id"] != model_id:
            raise model_directory.DirectoryError("MODEL_VERIFICATION_REQUIRED")
        return SimpleNamespace(provider="local", model="counter", dimension=8,
                               paired_reranker="hidden", endpoint="internal", token="internal")

    monkeypatch.setattr(model_directory, "require_eligible", eligible)
    choices = await model_directory.business_choices(db, object())
    assert choices == [{
        "id": model_id, "provider": "local", "model": "counter", "display_name": "Open",
        "purpose": "embedding", "dimension": 8, "context_tokens": 512, "enabled": True,
        "default": True, "status": "verified", "error": None, "paired_reranker": None,
    }]


def test_profile_fingerprint_ignores_endpoint_and_timeout_fields():
    base = mock_embedding(dimension=8)
    first = profile_from_computation(base)
    second = profile_from_computation(EmbeddingComputation(
        **{
            **base.__dict__,
            "extra_options": {
                "registry_model_id": "registry-other",
                "endpoint": "https://example.invalid",
                "timeout_seconds": 999,
            },
        },
    ))
    assert first is not None and second is not None
    assert first.key == second.key
    assert first.dimension == 8


def test_profile_fingerprint_changes_with_real_vector_space_fields():
    base = mock_embedding(dimension=8)
    changed_dimension = mock_embedding(dimension=16)
    first = profile_from_computation(base)
    second = profile_from_computation(changed_dimension)
    assert first is not None and second is not None
    assert first.key != second.key

    from app.services.embedding_contract import computation
    from app.services.embedding_profile import profile_from_compute

    doc_id, build_id = uuid4(), uuid4()
    chunk = SimpleNamespace(
        chunk_id=uuid4(), build_id=build_id, doc_id=doc_id,
        seq=0, text="alpha", sha=sha256(b"alpha").digest(),
    )
    build = SimpleNamespace(
        build_id=build_id, doc_id=doc_id, count=1,
        artifact_sha=sha256(b"build").digest(),
    )
    from app.services.embedding_contract import Space

    spec = computation(build, [chunk], Space(8, 0))
    spec_other = {
        **spec,
        "model": {**spec["model"], "model": "counter-v2"},
    }
    profile_a = profile_from_compute(spec)
    profile_b = profile_from_compute(spec_other)
    assert profile_a.dimension == profile_b.dimension == 8
    assert profile_a.model != profile_b.model
    assert profile_a.key != profile_b.key


def test_provider_profile_identity_is_model_driven_not_fixed_dimension():
    config = EmbeddingComputation(
        identity="siliconflow/provider-managed",
        provider="siliconflow",
        model=provider_contract.MODEL,
        revision=provider_contract.REVISION,
        dimension=4096,
        metric="cosine",
        binding_revision=0,
        target_space="siliconflow-provider-managed/1",
        shard_size=128,
        extra_options={"native_dimension": 4096},
    )
    profile = profile_from_computation(config)
    assert profile is not None
    assert profile.dimension == 4096
    assert profile.model == provider_contract.MODEL
    assert profile.revision == provider_contract.REVISION
    assert profile.vector_space.contract_version == "cdp-vector-space/provider-v1"


def test_retrieval_parameter_contract_rejects_bad_values():
    with pytest.raises(RetrievalUnavailable) as blank:
        _check_params("   ", 10, 5)
    assert blank.value.code == "QUERY_REQUIRED"
    with pytest.raises(RetrievalUnavailable) as top_n:
        _check_params("hello", 5, 6)
    assert top_n.value.code == "TOP_N_EXCEEDS_TOP_K"
    with pytest.raises(RetrievalUnavailable) as top_k:
        _check_params("hello", 0, 0)
    assert top_k.value.code == "TOP_K_INVALID"

    with pytest.raises(ValidationError):
        DocumentRetrievalSearchRequest(
            build_id=uuid4(), embedding_id=uuid4(),
            query=" ", top_k=5, top_n=2,
        )
    with pytest.raises(ValidationError):
        RetrievalConsoleSearchRequest(
            kb_ids=[uuid4()], profile_key="profile",
            chunker_id="recursive", query="hello", top_k=3, top_n=4,
        )


def test_mock_query_embedding_uses_selected_profile_dimension():
    import asyncio

    profile = profile_from_computation(mock_embedding(dimension=8))
    assert profile is not None
    vector = asyncio.run(MockQueryEmbedding().embed(
        profile.computation(), "hello retrieval",
    ))
    assert len(vector) == 8

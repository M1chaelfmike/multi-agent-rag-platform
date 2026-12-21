from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from app.services.retrieval_execution import dense_key, require_unchanged, RetrievalExecution
from app.services.multi_implementation_retrieval import RetrievalUnavailable


def test_binding_identity_and_sort_order():
    resource = NS(document=NS(document_id=uuid4(), source_version_id=uuid4()),
                  build=NS(build_id=uuid4()), artifact=NS(embedding_id=uuid4()),
                  index_version_id=uuid4(), stored_object_id=uuid4(), binding_kb_ids=(uuid4(),))
    require_unchanged([resource], [resource])
    for field in ("index_version_id", "stored_object_id", "binding_kb_ids"):
        with pytest.raises(RetrievalUnavailable, match="资源版本"):
            require_unchanged([resource], [NS(**{**vars(resource), field: (uuid4(),)})])
    assert dense_key("l2", 1., 1) < dense_key("l2", 2., 1)
    assert dense_key("cosine", 1., 1) > dense_key("cosine", 2., 1)
    with pytest.raises(RetrievalUnavailable):
        dense_key("cosine", float("nan"), 1)


@pytest.mark.asyncio
async def test_revoke_before_rerank_never_sends(monkeypatch):
    async def revoked():
        raise RetrievalUnavailable("RETRIEVAL_SCOPE_CHANGED", "revoked", status=409)

    async def dense(*args):
        return [object(), object()]

    service = NS(api=NS(policy=NS(actor=uuid4())), db=NS(bind=None), transport=None,
                 adapter=None, reranker_transport=lambda *a: pytest.fail("egress on revoked scope"))
    plan = NS(selected_kb_ids=[uuid4()])
    execution = RetrievalExecution(service, plan, revoked)
    monkeypatch.setattr(execution, "dense", dense)
    with pytest.raises(RetrievalUnavailable, match="revoked"):
        await execution.search("private", 2, 2, True)

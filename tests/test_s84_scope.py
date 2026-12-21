"""Selection is an ACL boundary. A catalogue hint is never a body filter."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.workflow import RunCreate, SourceScope
from app.services.workflow import tools
from app.services.workflow.matching import explicit_names, rank_documents
from app.services.workflow.policies.intent import Intent


def test_manual_contract():
    a, b = uuid4(), uuid4()
    for kind, ids in [("auto", [a]), ("only_kb", []), ("only_documents", [a, a]),
                      ("only_documents", [uuid4() for _ in range(9)])]:
        with pytest.raises(ValidationError):
            SourceScope(kind=kind, ids=ids)
    def identity(doc):
        return RunCreate(question="主题", source_scope=dict(kind="only_documents", ids=[doc])).model_dump(
            mode="json", exclude_unset=True)
    assert identity(a) != identity(b)
    assert RunCreate(question="主题").model_dump(exclude_unset=True) == {"question": "主题"}


def test_optional_ranking_and_name_variants():
    row = dict(document_id=uuid4(), name="文档", filename="Cloud-data.PDF",
               title="数据中心", ai_title="云服务的能耗", keywords=["机房"], description="服务器冷却系统。")
    assert not rank_documents([row], ["请比较这两份报告", "2024 年"])
    assert rank_documents([row], ["机房", "冷却系统"])[0]["fields"] == ["keywords", "description"]
    assert rank_documents([row], ["云服务"])[0]["fields"] == ["ai_title"]
    assert explicit_names("请比较 cloud data.pdf 和 unknown.pdf", [row]) is None
    assert explicit_names("请总结 CLOUD DATA.pdf", [row]) == ["Cloud-data.PDF"]


@pytest.mark.asyncio
async def test_hard_intersection_and_no_false_positive(monkeypatch):
    kb, other, a, b = (uuid4() for _ in range(4))
    api = SimpleNamespace(actor=SimpleNamespace(role="ADMIN", password_change_required=False),
                          transaction=lambda **_: nullcontext())
    monkeypatch.setattr(tools, "_libraries", AsyncMock(return_value=[dict(kb_id=kb, name="研究库")]))
    rows = [dict(document_id=a, name="经济资料.pdf", filename="Economy.pdf", description=None),
            dict(document_id=b, name="课程.pdf", filename="Lesson.pdf", description="格式塔心理学")]
    catalogue = AsyncMock(return_value=(rows, {a: {kb}, b: {kb}}))
    monkeypatch.setattr(tools, "_catalogue", catalogue)
    intent = Intent(intent="rag_qa", action="answer")
    q = "格式塔心理学最初在哪个学派形成？"
    unrestricted = await tools.resolve_scope(api, intent, question=q)
    assert unrestricted.document_ids == (a, b)
    assert unrestricted.matches[0]["document_id"] == str(b)
    manual = SourceScope(kind="only_documents", ids=[a])
    guarded = await tools.resolve_scope(api, intent, source=manual, question=q)
    assert guarded.document_ids == (a,) and guarded.matches[0]["fields"] == ["selected"]
    assert (await tools.resolve_scope(api, intent, source=manual, question="请解释 Lesson.pdf")).clarification
    assert (await tools.resolve_scope(api, intent, source=SourceScope(kind="only_kb", ids=[other]),
                                      question=q)).clarification
    both = SourceScope(kind="only_documents", ids=[a, b])
    compared = await tools.resolve_scope(api, intent, source=both, question="比较这两份报告")
    assert compared.comparison and compared.document_ids == (a, b)
    catalogue.return_value = (rows[:1], {a: {kb}})
    assert await tools.freeze_scope(api, both, None) is None
    assert (await tools.resolve_scope(api, intent, source=both, question=q)).clarification

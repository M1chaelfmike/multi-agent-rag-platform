"""Fixed model outputs test contracts and decisions, not classification accuracy."""

import json

import pytest

from app.services.workflow.policies.intent import parse_intent, route


@pytest.mark.parametrize("kind,action,path", [
    ("general_chat", "chat", "direct"),
    ("system_help", "help", "direct"),
    ("kb_query", "list", "system"),
    ("document_query", "versions", "system"),
    ("task_query", "failed", "system"),
    ("model_query", "capabilities", "system"),
    ("rag_qa", "answer", "rag"),
    ("document_summary", "summarize", "rag"),
    ("document_compare", "compare", "rag"),
    ("clarification", "clarify", "clarify"),
    ("unsupported", "unsupported", "unsupported"),
])
def test_routes(kind, action, path):
    output = dict(intent=kind, action=action)
    if kind in {"document_query", "document_summary", "document_compare"}:
        output["document_names"] = ["论文甲", "Paper B"]
    result = route(parse_intent(json.dumps(output)))
    assert result.path == path
    assert result.source_limited == (path == "system" or "document_names" in output)


def test_candidates_are_scoped():
    result = parse_intent({
        "intent": "document_compare", "action": " select_documents ",
        "kb_names": [" NLP ", "NLP"], "keywords": ["否定", "5 ms"],
        "time_range": " last week ", "sort_by": "created_at", "sort_order": "desc",
        "limit": 3, "source": "only_documents",
    })
    assert result.kb_names == ["NLP"] and result.time_range == "last week"
    assert result.keywords == ["否定", "5 ms"] and result.limit == 3
    assert route(result).path == "select_then_rag"
    assert route(result).source_limited
    assert route(result, ambiguous=True).path == "clarify"


@pytest.mark.parametrize("extra", [
    {"limit": 0}, {"limit": 101}, {"limit": True}, {"limit": "3"},
    {"sort_by": "sql"}, {"sort_order": "asc"}, {"action": "delete"},
    {"action": "failed"}, {"intent": "write"}, {"kb_names": [" "]},
    {"document_names": [123]}, {"source": "admin"}, {"actor": "user"},
    {"role": "SUPER_ADMIN"}, {"permissions": ["all"]}, {"kb_ids": ["x"]},
    {"document_id": "id"}, {"sql": "SELECT 1"},
])
def test_invalid_or_privileged_fields(extra):
    with pytest.raises(ValueError):
        parse_intent({"intent": "kb_query", "action": "list", **extra})


@pytest.mark.parametrize("raw", ["{", "null", "[]", "{}", "text", '{"intent":"kb_query","action":"delete","action":"list"}'])
def test_malformed_json(raw):
    with pytest.raises(ValueError):
        parse_intent(raw)


def test_missing_target_and_explicit_source():
    query = dict(intent="rag_qa", action="answer")
    limited = parse_intent(dict(query, source="only_documents"))
    assert route(limited).path == "clarify"
    assert route(limited, target_resolved=True).source_limited
    assert route(parse_intent(dict(query, source="only_kb"))).path == "clarify"
    assert route(parse_intent(dict(query, kb_names=["研究"]))).source_limited
    opt_out = parse_intent(dict(query, source="no_retrieval"))
    assert route(opt_out).path == "direct"
    assert route(opt_out, source_limited=True).path == "clarify"
    assert route(parse_intent(dict(query, clarification=["哪一篇？"]))).path == "clarify"
    compare = parse_intent(dict(intent="document_compare", action="compare", document_names=["A", "A"]))
    assert route(compare).path == "clarify"


@pytest.mark.parametrize("kind,action,source", [
    ("document_compare", "select_documents", "only_kb"),
    ("document_query", "list", "only_kb"),
    ("document_query", "list", "only_documents"),
    ("document_query", "detail", "auto"),
    ("kb_query", "documents", "auto"),
])
def test_missing_scope_cannot_expand_to_all(kind, action, source):
    intent = parse_intent(dict(intent=kind, action=action, source=source))
    assert route(intent).path == "clarify"
    assert route(intent, target_resolved=True).path in {"select_then_rag", "system"}


@pytest.mark.parametrize("question,action,names", [
    ("现在有哪些库，每个库里各有几份文件？", "stats", []),
    ("麻烦列一下知识库的名字", "list", []),
    ("各知识库的文档数量，以及其中能搜到的有多少？", "coverage", []),
    ("请统计每个库可检索的文件总数", "searchable_stats", []),
    ("“年度报表”内有多少篇文章？", "stats", ["年度报表"]),
    ("Team-Data 里有几个文件？", "stats", ["Team-Data"]),
    ("当前有几个知识库？", "count", []),
])
def test_pure_inventory_intent(question, action, names):
    from app.services.workflow.inventory import inventory_intent, split_inventory
    assert split_inventory(question) == (None, question)
    intent = inventory_intent(question)
    assert intent and intent.intent == "kb_query" and intent.action == action
    assert intent.kb_names == names and intent.limit is None


@pytest.mark.parametrize("question", [
    "总结我最近上传的两份文档", "分析知识库中的合同内容", "删除知识库和其中的文档",
    "知识库最近三天失败的文档有多少？", "列出知识库中的文档", "请对比这些知识库中的政策",
])
def test_inventory_does_not_drop_content_or_filters(question):
    from app.services.workflow.inventory import inventory_intent
    assert inventory_intent(question) is None

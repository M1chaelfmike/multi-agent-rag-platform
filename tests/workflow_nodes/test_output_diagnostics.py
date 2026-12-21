"""Strict JSON boundaries with local response fixtures only."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import SecretStr

from app.schemas.chat import GenerationOptions, InvocationContext, Message, ResponseFormat
from app.schemas.workflow import WorkflowConfig
from app.services import chat_gateway as gateway, model_attempt
from app.services.model_registry import Model, ModelError
from app.services.workflow import host
from app.services.workflow.policies.evaluation import evaluate
from app.services.workflow.policies.intent import parse_intent, route
from app.services.workflow.policies.rewrite import plan_queries
from app.services.workflow.policies.verification import parse_verification

PRIVATE = "DO_NOT_RECORD"
MODEL = Model("dashscope", "qwen4-max", "chat", "openai_vision",
              "https://offline.invalid", SecretStr(PRIVATE), registry_id=uuid4())
OPTIONS = GenerationOptions(thinking="disabled", response_format=ResponseFormat(type="json_object"))
CTX = InvocationContext(graph_key="workflow", node_key="rewrite", node_execution_id=str(uuid4()),
                        run_id=str(uuid4()))
QUESTION = Message(role="user", content="Return JSON " + PRIVATE)


def response(text, finish="stop"):
    message = dict(content=text, reasoning_content=PRIVATE)
    return dict(choices=[dict(message=message, finish_reason=finish)],
                usage=dict(prompt_tokens=12, completion_tokens=7, total_tokens=19))


@pytest.mark.asyncio
@pytest.mark.parametrize("text,code", [
    ('{"x":', "JSON_SYNTAX_INVALID"),
    ('\x60\x60\x60json\n{"queries":[]}\n\x60\x60\x60', "JSON_SYNTAX_INVALID"),
    ('{} extra', "JSON_SYNTAX_INVALID"),
    ('{"x":NaN}', "JSON_SYNTAX_INVALID"),
    ('{"x":Infinity}', "JSON_SYNTAX_INVALID"),
    ('["' + PRIVATE + '"]', "JSON_ROOT_NOT_OBJECT"),
    ('null', "JSON_ROOT_NOT_OBJECT"),
    ('false', "JSON_ROOT_NOT_OBJECT"),
])
async def test_gateway_strict(monkeypatch, caplog, text, code):
    post = AsyncMock(return_value=response(text))
    monkeypatch.setattr(gateway, "post_model", post)
    with caplog.at_level("INFO"), pytest.raises(ModelError) as error:
        await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX)
    assert str(error.value) == "CHAT_JSON_OUTPUT_INVALID"
    assert error.value.diagnostic["code"] == code
    if text == '{"x":':
        assert error.value.diagnostic["position"] == 5
    if text.startswith("["):
        assert error.value.diagnostic["root"] == "array"
    assert code in caplog.text and CTX.node_execution_id in caplog.text
    assert PRIVATE not in caplog.text
    assert post.await_count == 1
    payload = post.await_args.args[2]
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["enable_thinking"] is False
    record = gateway.invocation_observations()[0]
    assert record["error_code"] == "CHAT_JSON_OUTPUT_INVALID"
    assert "content" not in record and PRIVATE not in str(record)


@pytest.mark.asyncio
async def test_provider_success_policy_failure(monkeypatch, caplog):
    result = response('{"intent":"rag_qa","action":"' + PRIVATE + '"}')
    monkeypatch.setattr(gateway, "post_model", AsyncMock(return_value=result))
    ctx = CTX.model_copy(update={"node_key": "intent"})
    with caplog.at_level("INFO"):
        value = await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, ctx)
        record = gateway.invocation_observations()[0]
        assert record["status"] == "success" and record["usage"]["total_tokens"] == 19
        with pytest.raises(ValueError) as error:
            parse_intent(value.content)
        assert host.public_code(error.value) == "WORKFLOW_INVALID_OUTPUT"
        assert error.value.diagnostic["code"] == "INTENT_ACTION_INVALID"
        assert record["status"] == "success"
    assert PRIVATE not in caplog.text


@pytest.mark.parametrize("raw,code", [
    ('{"intent":"rag_qa","intent":"general_chat","action":"chat"}', "JSON_DUPLICATE_KEY"),
    ({"intent": "rag_qa"}, "OUTPUT_FIELD_MISSING"),
    ({"intent": "rag_qa", "action": "answer", "limit": "2"}, "OUTPUT_TYPE_INVALID"),
    ({"intent": "rag_qa", "action": "answer", "source": PRIVATE}, "OUTPUT_ENUM_INVALID"),
    ({"intent": "rag_qa", "action": "answer", PRIVATE: PRIVATE}, "OUTPUT_EXTRA_FIELD"),
    ({"intent": "rag_qa", "action": "chat"}, "INTENT_ACTION_INVALID"),
    ({"intent": "kb_query", "action": "list", "sort_order": "asc"}, "OUTPUT_FIELD_MISSING"),
])
def test_intent_diagnostic(raw, code):
    with pytest.raises(ValueError) as error:
        parse_intent(raw)
    assert error.value.diagnostic["code"] == code
    assert PRIVATE not in str(error.value.diagnostic)
    assert PRIVATE not in str(error.value)


@pytest.mark.parametrize("fields,code", [
    (dict(supporting_refs=[3]), "EVIDENCE_REF_UNKNOWN"),
    (dict(supporting_refs=["1"]), "OUTPUT_TYPE_INVALID"),
    (dict(supporting_refs=[]), "COVERAGE_INCONSISTENT"),
    (dict(conflicts=[PRIVATE]), "COVERAGE_INCONSISTENT"),
    (dict(coverage="partial"), "COVERAGE_INCONSISTENT"),
    (dict(coverage="insufficient"), "COVERAGE_INCONSISTENT"),
    (dict(coverage=PRIVATE), "OUTPUT_ENUM_INVALID"),
])
def test_assessment(fields, code):
    path = route(parse_intent({"intent": "rag_qa", "action": "answer"}))
    values = dict(coverage="sufficient", supporting_refs=[1], missing=[])
    with pytest.raises(ValueError) as error:
        evaluate(path, {1: 0.8}, semantic=json.dumps(values | fields))
    assert error.value.diagnostic["code"] == code
    assert PRIVATE not in str(error.value.diagnostic)


def test_verification_refs_and_paths():
    issue = dict(code="citation", detail=PRIVATE, refs=[3])
    with pytest.raises(ValueError) as error:
        parse_verification(dict(status="failed", issues=[issue]), [1])
    assert error.value.diagnostic["code"] == "EVIDENCE_REF_UNKNOWN"
    with pytest.raises(ValueError) as error:
        parse_verification(dict(status="failed", issues=[issue | {"refs": [True]}]), [1])
    assert error.value.diagnostic["path"] == "issues[].refs[]"
    assert PRIVATE not in str(error.value.diagnostic)
    assert parse_verification('{"status":"passed","issues":[]}', [1]) == ()


def test_rewrite():
    plan = plan_queries("original", '{"queries":["valid"]}')
    assert [q.text for q in plan.queries] == ["original", "valid"]
    for raw, code in [('{"queries":[false]}', "OUTPUT_TYPE_INVALID"),
                      ('{"queries":[],"queries":["x"]}', "JSON_DUPLICATE_KEY")]:
        plan = plan_queries("original", raw)
        assert plan.fallback_reason == "invalid_rewrite"
        assert [q.text for q in plan.queries] == ["original"]
        assert plan.output_diagnostic["code"] == code


@pytest.mark.asyncio
async def test_successful_provider_attempt_is_preserved_on_gateway_failure(monkeypatch, caplog):
    record = AsyncMock()
    monkeypatch.setattr(model_attempt, "record_call_async", record)

    async def provider(model, *args):
        async with model_attempt.attempt(**model_attempt.model_fields(model)) as metric:
            result = response("[" + PRIVATE, finish=PRIVATE)
            metric["usage"] = result["usage"]
            return result

    monkeypatch.setattr(gateway, "post_model", provider)
    with caplog.at_level("INFO"), pytest.raises(ModelError, match="CHAT_JSON_OUTPUT_INVALID"):
        await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX)
    record.assert_awaited_once()
    usage = record.await_args.kwargs
    assert usage["success"] and usage["total_tokens"] == 19
    observation = gateway.invocation_observations()[0]
    assert observation["status"] == "failed" and observation["node_execution_id"] == CTX.node_execution_id
    assert PRIVATE not in caplog.text
    assert str(MODEL.registry_id) in caplog.text
    assert '"response_format": "json_object"' in caplog.text
    assert "'enable_thinking': False" in caplog.text


@pytest.mark.asyncio
async def test_host_preserves_code_and_hides_unknown_fields(monkeypatch, caplog):
    rt = SimpleNamespace(run_id=uuid4(), current=uuid4(), key="intent", start=AsyncMock(), fail=AsyncMock())

    async def execute(*args):
        parse_intent({"intent": "rag_qa", "action": "answer", PRIVATE: PRIVATE})

    monkeypatch.setattr(host, "execute", execute)
    await host.Host(object(), factory=lambda ticket: rt)._run(rt)
    rt.fail.assert_awaited_once_with("WORKFLOW_INVALID_OUTPUT")
    assert "OUTPUT_EXTRA_FIELD" in caplog.text and str(rt.current) in caplog.text
    assert PRIVATE not in caplog.text


def test_nested_duplicate_and_verdict_remain_strict():
    with pytest.raises(ValueError) as err:
        parse_verification('{"status":"failed","issues":[{"code":"a","code":"b"}]}', [1])
    assert err.value.diagnostic["code"] == "JSON_DUPLICATE_KEY"
    with pytest.raises(ValueError) as err:
        parse_verification('{"status":"failed","issues":[]}', [1])
    assert err.value.diagnostic["code"] == "VERDICT_INCONSISTENT"


@pytest.mark.asyncio
async def test_valid_json_and_business_result(monkeypatch):
    text = '{"queries":["气温 5 °C"]}'
    monkeypatch.setattr(gateway, "post_model", AsyncMock(return_value=response(text)))
    value = await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX)
    assert value.content == text
    assert plan_queries("temperature", value.content).queries[-1].text == "气温 5 °C"


@pytest.mark.asyncio
@pytest.mark.parametrize("items", [[PRIVATE], ["query1", "query2"], ["x" * 8000], ["x", " x "]])
async def test_p02_array_matches_object_plan(monkeypatch, caplog, items):
    raw = " \n" + json.dumps(items)
    post = AsyncMock(side_effect=[response(raw), response(json.dumps({"queries": items}))])
    monkeypatch.setattr(gateway, "post_model", post)
    with caplog.at_level("INFO"):
        array = await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX, _p02_query_limit=2)
        obj = await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX, _p02_query_limit=2)
    config = WorkflowConfig(rewrite_mode="multi")
    plan = plan_queries("original", array.content, config=config)
    assert not plan.fallback_reason and not plan.truncated
    assert plan == plan_queries("original", obj.content, config=config)
    assert obj.content == json.dumps({"queries": items})
    assert json.loads(array.content) == {"queries": items}
    assert post.await_count == 2 and post.await_args_list[0].args[2] == post.await_args_list[1].args[2]
    assert caplog.text.count("P02_QUERY_ARRAY") == 1
    assert '"normalization_result": "wrapped"' in caplog.text
    assert '"root": "array"' in caplog.text and '"normalized_root": "object"' in caplog.text
    assert CTX.node_execution_id in caplog.text and '"node": "rewrite"' in caplog.text
    assert PRIVATE not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    '[]', '[""]', '["  "]', '["a", null]', '["a", 1]', '["a", false]', '["a", " "]',
    '[["a"]]', '[{"queries":["a"]}]', '["a","b","c"]', json.dumps(["x" * 8001]),
    r'["\u0000"]', r'["\ud800"]', '["a"] extra', '[NaN]', '[Infinity]', '["a",',
])
async def test_p02_invalid_array_never_salvaged(monkeypatch, caplog, raw):
    post = AsyncMock(return_value=response(raw))
    monkeypatch.setattr(gateway, "post_model", post)
    with pytest.raises(gateway.JSONContentError) as err:
        await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX, _p02_query_limit=2)
    assert err.value.diagnostic["code"] in {"JSON_SYNTAX_INVALID", "JSON_ROOT_NOT_OBJECT"}
    assert '"normalization_result": "rejected"' in caplog.text
    assert PRIVATE not in caplog.text
    post.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("node", ["intent", "evaluation", "verification"])
async def test_array_policy_cannot_enable_other_nodes(monkeypatch, caplog, node):
    monkeypatch.setattr(gateway, "post_model", AsyncMock(return_value=response('["a"]')))
    ctx = CTX.model_copy(update={"node_key": node})
    with pytest.raises(gateway.JSONContentError) as err:
        await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, ctx, _p02_query_limit=1)
    assert err.value.diagnostic["code"] == "JSON_ROOT_NOT_OBJECT"
    assert "P02_QUERY_ARRAY" not in caplog.text


@pytest.mark.asyncio
async def test_p02_single_slot_and_duplicate_key(monkeypatch):
    post = AsyncMock(side_effect=[response('["a","b"]'), response('{"queries":[],"queries":["a"]}')])
    monkeypatch.setattr(gateway, "post_model", post)
    with pytest.raises(gateway.JSONContentError):
        await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX, _p02_query_limit=1)
    result = await gateway.invoke_chat(MODEL, [QUESTION], OPTIONS, CTX, _p02_query_limit=1)
    plan = plan_queries("original", result.content)
    assert plan.output_diagnostic["code"] == "JSON_DUPLICATE_KEY"
    assert plan.fallback_reason == "invalid_rewrite"


@pytest.mark.asyncio
async def test_p03_extra_shape_only_and_host_rejection(monkeypatch, caplog):
    rt = SimpleNamespace(run_id=uuid4(), current=uuid4(), key="evaluation", start=AsyncMock(), fail=AsyncMock())
    path = route(parse_intent({"intent": "rag_qa", "action": "answer"}))
    raw = dict(coverage="sufficient", supporting_refs=[1], missing=[], conflicts=[],
               explanation=PRIVATE, **{PRIVATE: [[{PRIVATE: PRIVATE}]], "reason": False, "x": 5})

    async def execute(*args):
        evaluate(path, {1: 0.8}, semantic=json.dumps(raw))

    monkeypatch.setattr(host, "execute", execute)
    await host.Host(object(), factory=lambda ticket: rt)._run(rt)
    rt.fail.assert_awaited_once_with("WORKFLOW_INVALID_OUTPUT")
    entry = next(r.getMessage() for r in caplog.records if "workflow_output_rejected" in r.getMessage())
    assert str(rt.current) in entry and "node=evaluation" in entry and PRIVATE not in caplog.text
    diag = json.loads(entry.split("diagnostic=")[1])
    assert diag["code"] == "OUTPUT_EXTRA_FIELD" and diag["normalization_result"] == "rejected"
    assert diag["normalization_code"] == "P03_EXTRA_FIELDS"
    assert diag["extra_count"] == 4 and diag["description_matches"] == ["explanation", "reason"]
    assert diag["nested_object"] and diag["omitted_shapes"] == 0
    assert diag["extra_shapes"] == [
        dict(label="explanation", type="string", length=len(PRIVATE), nested_object=False),
        dict(label=None, type="array", length=1, nested_object=True),
        dict(label="reason", type="boolean", length=None, nested_object=False),
        dict(label=None, type="number", length=None, nested_object=False),
    ]


@pytest.mark.parametrize("bad,code", [
    ({"supporting_refs": ["1"]}, "OUTPUT_TYPE_INVALID"),
    ({"supporting_refs": [0]}, "OUTPUT_CONSTRAINT_INVALID"),
    ({"coverage": None}, "OUTPUT_ENUM_INVALID"),
])
def test_p03_extras_do_not_replace_field_validation(bad, code):
    path = route(parse_intent({"intent": "rag_qa", "action": "answer"}))
    raw = dict(coverage="sufficient", supporting_refs=[1], missing=[]) | bad
    raw.update({PRIVATE + str(i): None for i in range(15)})
    with pytest.raises(ValueError) as err:
        evaluate(path, {1: 0.8}, semantic=raw)
    diag = err.value.diagnostic
    assert diag["code"] == code and diag["extra_count"] == 15 and diag["omitted_shapes"] == 3
    assert PRIVATE not in str(diag)


@pytest.mark.parametrize("raw,code", [
    ('{"coverage":"sufficient","supporting_refs":[1],"missing":[],"explanation":"ok"}',
     "OUTPUT_EXTRA_FIELD"),
    ('{"coverage":"sufficient","supporting_refs":[1],"reason":"ok"}', "OUTPUT_FIELD_MISSING"),
    ('{"coverage":"sufficient","supporting_refs":[1],"missing":[],"missing":[]}', "JSON_DUPLICATE_KEY"),
])
def test_p03_never_drops_or_invents_fields(raw, code):
    path = route(parse_intent({"intent": "rag_qa", "action": "answer"}))
    with pytest.raises(ValueError) as err:
        evaluate(path, {1: 0.8}, semantic=raw)
    assert err.value.diagnostic["code"] == code

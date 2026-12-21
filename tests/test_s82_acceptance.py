"""PG17 + ASGI acceptance. Requires cdp-s82-test with the isolated S8.2 network."""
import asyncio
import json
import os
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.api.authentication import COOKIE
from app.services.workflow import configuration
from app.services.workflow.retention import maintain
from tests.fixtures.s82_corpus import DEFAULT_REPORTS
from tests.fixtures.s82_model import GENERAL, FC, MULTI, REPLAN, SINGLE
from tests.fixtures.s82_server import harness

pytestmark = [
    pytest.mark.skipif(os.getenv("CDP_S82_TEST") != "cdp-s82-pg", reason="requires the isolated S8.2 cluster"),
    pytest.mark.asyncio(loop_scope="module"),
]
OPTIONS = {"mode": "agents", "retrieval": {"mode": "lexical"}, "rerank": {"enabled": False}, "streaming": False}


def client(app, actor):
    return AsyncClient(transport=ASGITransport(app=app), base_url="https://s82/api/v1/workflows/",
                       cookies={COOKIE: actor.token}, headers={"Origin": "https://s82", "X-CDP-CSRF": "1"})


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def lab(request):
    async with harness(reports=getattr(request, "param", DEFAULT_REPORTS)) as (app, lab):
        lab.app = app
        lab.host = app.state.workflow_host
        async with client(app, lab.admin) as admin:
            lab.client = admin
            yield lab


async def submit(lab, question=MULTI, *, case=None, body=None, key=None):
    lab.model.case = case
    accepted = await lab.client.post("runs", headers={"Idempotency-Key": key or str(uuid4())},
                                     json=body or dict(question=question, overrides=OPTIONS))
    assert accepted.status_code == 202, accepted.text
    return "runs/" + accepted.json()["run_id"]


async def wait(lab, path):
    task = lab.host.tasks.get(UUID(path[5:]))
    if task:
        async with asyncio.timeout(45):
            await asyncio.gather(task, return_exceptions=True)


async def read(lab, path):
    response = await lab.client.get(path)
    assert response.status_code == 200, response.text
    return response.json()


async def finished(lab, path):
    await wait(lab, path)
    run = await read(lab, path)
    assert run["status"] == "completed", (run["status"], run["error_code"])
    nodes = await read(lab, path + "/nodes")
    assert not any(n["status"] == "running" for n in nodes)
    return run, nodes


async def events(lab, path, **options):
    data = await lab.client.get(path + "/events", **options)
    assert data.status_code == 200 and data.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in data.text.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("version", ["s8.1-f", "s8.1"])
async def test_fixed_and_legacy_history(lab, monkeypatch, version):
    if version == "s8.1":
        # A synthetic legacy snapshot is still executed by the actual host, never a canned result.
        preflight = configuration.preflight

        async def old(db, config):
            result = await preflight(db, config)
            result["snapshot"]["graph_version"] = "s8.1"
            result["snapshot"]["config"].pop("mode")
            return result

        monkeypatch.setattr(configuration, "preflight", old)
    path = await submit(lab, body=dict(question=SINGLE, overrides=dict(OPTIONS, mode="workflow")))
    run, nodes = await finished(lab, path)
    assert run["graph_version"] == version and run["snapshot"]["graph_version"] == version
    assert run["result"]["answer"] == "营业收入为 120 万元 [1]。"
    assert [n["node_key"] for n in nodes if n["status"] == "completed"] == [
        "intent", "route", "rewrite", "retrieval", "context", "evaluation", "generation", "verification"]
    assert not any(n["agent"] for n in nodes)
    assert run["usage"]["attempts"] == 5 and run["usage"]["total_tokens"] == 150
    assert (await read(lab, path + "/evidence/1"))["document_id"] == str(lab.documents["2026年11月"])
    assert (await events(lab, path))[-1]["kind"] == "run.completed"


@pytest.mark.parametrize("question,expected", [
    (GENERAL, "o1"), (FC, "o1"), (SINGLE, "o1 o2 r1 o3"),
    (MULTI, "o1 o2 r1 r2 o3 a1 o4"), (REPLAN, "o1 o2 r1 r2 o3 r3 o4 a1 o5"),
])
async def test_paths_and_replay(lab, question, expected):
    key = str(uuid4())
    path = await submit(lab, question, key=key)
    run, nodes = await finished(lab, path)
    assert run["graph_version"] == "s8.2" and run["snapshot"]["config"]["mode"] == "agents"
    assert set(run["snapshot"]["bindings"]) == {"orchestrator", "analysis", "research"}
    assert "未授权" not in json.dumps([run, nodes], ensure_ascii=False)
    ordered = sorted(nodes, key=lambda n: (n["agent"]["plan_version"], n["node_key"] != "orchestrator",
                                           n["round_no"]))
    ids = [n["agent"]["task_id"] for n in ordered]
    assert ids == expected.split()
    assert len({n["execution_id"] for n in nodes}) == len(ids)
    details = {n["agent"]["task_id"]: await read(lab, path + "/nodes/" + n["execution_id"]) for n in nodes}
    assert all(n["inputs"]["question"] == question and n["status"] == "completed" for n in details.values())
    calls = lab.model.calls[path[5:]]
    assert run["usage"]["logical_calls"] == run["usage"]["attempts"] == len(calls)
    if question == FC:
        assert not calls and run["usage"]["total_tokens"] is None
    else:
        assert run["usage"]["total_tokens"] == 30 * len(calls)
    for n in details.values():
        expected_calls = sum(execution == n["execution_id"] for _, _, execution in calls)
        if question == FC:
            assert n["calls"] == [] and n["usage"]["attempts"] == expected_calls == 0
        else:
            assert len(n["calls"]) == n["usage"]["attempts"] == expected_calls > 0
    full = await events(lab, path)
    assert [e["seq"] for e in full] == list(range(1, run["last_seq"] + 1))
    assert [e["kind"] for e in (full[0], full[-1])] == ["run.queued", "run.completed"]
    assert {e["payload"]["agent"]["task_id"] for e in full if e["kind"] == "node.started"} == set(ids)
    cut = len(full) // 2
    assert await events(lab, path, headers={"Last-Event-ID": str(cut)}) == full[cut:]
    before = list(calls)
    assert await submit(lab, question, key=key) == path
    assert await read(lab, path) == run and await read(lab, path + "/nodes") == nodes
    assert before == calls and UUID(path[5:]) not in lab.host.tasks
    answer = run["result"]["answer"]
    if question == GENERAL:
        assert "环比" in answer and not details["o1"]["outputs"]["tools"]
    elif question == FC:
        assert "经营资料（合成）" in answer and details["o1"]["outputs"]["tools"][0]["name"] == "kb_query"
    else:
        assert details["o1"]["outputs"]["tools"][0]["name"] == "select_documents"
        assert "120" in answer and len(run["result"]["refs"]) == (1 if question == SINGLE else 2)
        assert all(len(state["documents"]) == 1 for role, state, _ in calls if role == "research")
        for role, state, _ in calls:
            if role == "research":
                period = "2026年11月" if state["task_id"] == "r1" else "2026年10月"
                assert period in state["documents"][0]
                assert all(period in passage["text"] for passage in state["evidence"])
        for ref in run["result"]["refs"]:
            evidence = await read(lab, path + "/evidence/" + str(ref))
            assert f"[{ref}]" in answer
            assert evidence["document_name"] in ("经营月报 · 2026年11月.pdf", "经营月报 · 2026年10月.pdf")
            assert "营业收入" in evidence["chunks"][0]["text"]
            assert evidence["provenance"]["ranks"][0]["lexical_projection_id"]
        if question != SINGLE:
            r1, r2 = details["r1"], details["r2"]
            assert r1["agent"]["parent_id"] == r2["agent"]["parent_id"] == "o2"
            assert r1["agent"]["documents"] != r2["agent"]["documents"]
            assert max(r1["started_at"], r2["started_at"]) < r2["finished_at"] < r1["finished_at"]
            assert {"r1", "r2"} <= set(details["o3"]["agent"]["depends_on"])
            assert details["o3"]["started_at"] >= r1["finished_at"]
            calculation = details["a1"]["outputs"]["tools"][0]
            assert calculation["output"]["result"] == "20" and calculation["output"]["unit"] == "%"
            current, previous = calculation["input"]["operands"]
            assert current["value"] == "120" and previous["value"] == "100"
            assert current["ref"] == r1["outputs"]["refs"][0]
            assert previous["ref"] == details["r3" if question == REPLAN else "r2"]["outputs"]["refs"][0]
            assert current["ref"] != previous["ref"]
            assert set(run["result"]["refs"]) == {current["ref"], previous["ref"]}
            assert "20%" in answer and "100" in answer
            if question == REPLAN:
                assert details["o3"]["outputs"]["reason"] and details["r2"]["outputs"]["gaps"]
                assert details["r3"]["agent"]["documents"] == details["r2"]["agent"]["documents"]
                assert "r2" in details["r3"]["agent"]["depends_on"]
                assert details["r3"]["outputs"]["refs"]
    print(path, [(n["agent"]["task_id"], n["node_key"], n["agent"]["plan_version"]) for n in nodes],
          "calls", len(calls), "SSE", len(full), "answer", answer)


@pytest.mark.parametrize("lab", [
    (("2025年9月", 640), ("2025年10月", 560)),
    (("2025年9月", None), ("2025年10月", 560)),
], indirect=True, ids=["decrease", "missing-after-research"])
async def test_alternate_reports(lab):
    # Identical request and model behaviour. Only the source material differs.
    question = "请对比最近两份经营月报，逐项引用营业收入并核算环比变化率。"
    capabilities = await read(lab, "capabilities")
    assert capabilities["executor_available"] and "lexical" in capabilities["modes"]
    check = await lab.client.post("validate", json={"overrides": OPTIONS})
    assert check.status_code == 200 and check.json()["valid"]
    assert set(check.json()["snapshot"]["bindings"]) == {"orchestrator", "research", "analysis"}
    path = await submit(lab, question)
    run, nodes = await finished(lab, path)
    result = run["result"]
    details = {n["agent"]["task_id"]: await read(lab, path + "/nodes/" + n["execution_id"]) for n in nodes}
    r1, r2 = details["r1"], details["r2"]
    assert max(r1["started_at"], r2["started_at"]) < r2["finished_at"] < r1["finished_at"]
    assert details["o3"]["started_at"] >= r1["finished_at"]
    assert "未授权" not in json.dumps([run, details], ensure_ascii=False)
    records = dict(lab.reports)
    cited = {}
    for ref in result["refs"]:
        passage = await read(lab, path + "/evidence/" + str(ref))
        period, = [key for key, doc in lab.documents.items() if str(doc) == passage["document_id"]]
        assert records[period] is not None and period not in cited
        assert f"{period} 营业收入 {records[period]} 万元" in passage["chunks"][0]["text"]
        assert any(period in line and str(records[period]) in line and f"[{ref}]" in line
                   for line in result["answer"].splitlines())
        cited[period] = ref
    assert set(cited) == {period for period, value in records.items() if value is not None}
    (prior_period, prior), (current_period, current) = lab.reports
    if prior is not None:
        # Independent local check. Do not call the workflow calculator for the expected value.
        expected = (Decimal(current) / Decimal(prior) - 1) * 100
        calculation, = details["a1"]["outputs"]["tools"]
        assert calculation["output"]["unit"] == "%" and Decimal(calculation["output"]["result"]) == expected
        assert [(v["period"], v["value"], v["ref"]) for v in calculation["input"]["operands"]] == [
            (period, str(records[period]), cited[period]) for period in (current_period, prior_period)
        ]
        assert result["answer_status"] == "answer" and f"{expected.normalize():f}%" in result["answer"]
        assert "r3" not in details
    else:
        assert r2["outputs"]["gaps"] and details["o3"]["outputs"]["reason"]
        retry = details["r3"]
        assert retry["agent"]["documents"] == r2["agent"]["documents"]
        assert "r2" in retry["agent"]["depends_on"] and retry["outputs"]["gaps"]
        searches = [branch["outputs"]["tools"][0] for branch in (r2, retry)]
        assert all(tool["name"] == "SEARCH" for tool in searches)
        assert len({tool["input"]["query"] for tool in searches}) == 2
        assert not retry["outputs"]["refs"] and not any(n["node_key"] == "analysis" for n in nodes)
        assert result["answer_status"] == "partial" and "不能计算环比" in result["answer"]
        assert "%" not in result["answer"] and len(result["refs"]) == 1
    stream = await events(lab, path)
    assert stream[-1]["kind"] == "run.completed" and stream[-1]["seq"] == run["last_seq"]
    assert run["usage"]["attempts"] == run["usage"]["logical_calls"] == len(lab.model.calls[path[5:]])
    print(lab.database, path, list(details), "calls", run["usage"]["attempts"],
          "SSE", len(stream), "answer", result["answer"])


async def test_roles_scheme_snapshot_and_revoked_history(lab):
    body = dict(name="隔离角色配置", config=dict(OPTIONS, nodes={
        "analysis": dict(temperature=0.15, max_tokens=768, thinking="disabled", prompt="核对明细 {{query}} {{state}}")}))
    async with client(lab.app, lab.user) as user, client(lab.app, lab.other) as other, client(lab.app, lab.sa) as sa:
        assert (await user.get("capabilities")).status_code == 403
        assert (await user.post("runs", json={})).status_code == 403
        created = await lab.client.post("schemes", json=body)
        assert created.status_code == 201, created.text
        scheme = created.json()
        route = "schemes/" + scheme["scheme_id"]
        assert (await other.get(route)).json() == scheme
        path = await submit(lab, body=dict(question=SINGLE, scheme_id=scheme["scheme_id"], expected_row_version=1))
        run, nodes = await finished(lab, path)
        assert (await other.get(path)).status_code == 404
        assert (await sa.get(path)).status_code == 200
        assert (await sa.put(route, json=dict(name="修改后的方案", row_version=1, config=OPTIONS))).status_code == 200
        snap = (await read(lab, path))["snapshot"]
        assert snap["config"]["nodes"]["analysis"]["prompt"] == body["config"]["nodes"]["analysis"]["prompt"]
        assert snap["bindings"]["analysis"]["parameters"]["max_tokens"] == 768
        assert snap["scheme_name"] == body["name"] and snap["row_version"] == 1
        assert (await lab.client.delete(route + "?row_version=2")).status_code == 204
        try:
            await retrieval_allowed(lab, False)
            for suffix in ("", "/nodes", "/nodes/" + nodes[0]["execution_id"], "/events", "/evidence/1"):
                assert (await lab.client.get(path + suffix)).status_code == 404
        finally:
            await retrieval_allowed(lab, True)
        assert await read(lab, path) == run


async def retrieval_allowed(lab, value):
    async with lab.factory.begin() as db:
        await db.execute(text("UPDATE v5_document_kb_links SET retrieval_enabled=:val WHERE kb_id=:id"),
                         dict(val=value, id=lab.kb))


@pytest.mark.parametrize("bad,action,code,path", [
    ('{"sensitive_DUMMY"', "-", "JSON_SYNTAX_INVALID", "$"),
    ("[]", "-", "JSON_ROOT_NOT_OBJECT", "$"),
    (dict(action="FINISH"), "FINISH", "OUTPUT_FIELD_MISSING", "answer"),
    (dict(action="DELEGATE", tasks=[dict(role="research", goal="sensitive_DUMMY", documents=[12])]),
     "DELEGATE", "OUTPUT_TYPE_INVALID", "tasks[].documents[]"),
    (dict(action="sensitive_DUMMY"), "-", "OUTPUT_ENUM_INVALID", "action"),
    (dict(action="CALL_TOOL", tool="select_documents", arguments={"sensitive_DUMMY": "private_DUMMY"}),
     "CALL_TOOL", "OUTPUT_EXTRA_FIELD", "arguments"),
    (dict(action="CLARIFY", answer="private_DUMMY", tasks=[]), "CLARIFY", "OUTPUT_ACTION_CONFLICT", "$"),
    (dict(action="DELEGATE", tasks=[dict(role="research", goal="sensitive_DUMMY", documents=["d1"])]),
     "DELEGATE", "INVALID_AGENT_SCOPE", "tasks[].documents"),
])
async def test_decision_diagnostic_written_by_host(lab, tmp_path, monkeypatch, bad, action, code, path):
    import logging
    from contextlib import closing
    from app.services.workflow.agents.orchestrator import log
    from tests.fixtures import s82_model

    monkeypatch.setattr(s82_model, "decision", lambda state, case: bad)
    output = tmp_path / "decisions.log"
    original = log.level
    with closing(logging.FileHandler(output, encoding="utf-8")) as sink:
        log.addHandler(sink)
        log.setLevel(logging.WARNING)
        try:
            url = await submit(lab, "user_DUMMY", case="rejected")
            await wait(lab, url)
            run = await read(lab, url)
            node, = await read(lab, url + "/nodes")
        finally:
            log.removeHandler(sink)
            log.setLevel(original)
    assert run["status"] == node["status"] == "failed"
    attempts = 1 if code in {"OUTPUT_ACTION_CONFLICT", "INVALID_AGENT_SCOPE"} else 2
    assert run["usage"]["attempts"] == attempts and run["usage"]["logical_calls"] == 1
    assert run["usage"]["retry_count"] == attempts - 1
    assert run["usage"]["total_tokens"] == 30 * attempts
    record, = output.read_text(encoding="utf-8").splitlines()
    assert record.startswith(f"agent_decision_rejected run={url[5:]} execution={node['execution_id']} round=1 ")
    assert f"action={action} " in record and record.endswith(f"code={code} path={path}")
    assert "DUMMY" not in record
    print(record)


@pytest.mark.parametrize("lab", [(("2024年12月", 280), ("2025年1月", 350))], indirect=True)
async def test_subject_with_hidden_twin_reversed_upload_and_revocation(lab, monkeypatch):
    from tests.fixtures import s82_model

    async with lab.factory.begin() as db:
        assert (await db.execute(text("""UPDATE v5_knowledge_bases SET name='云谷经营档案'
            WHERE kb_id=:id OR name='未授权库'"""), dict(id=lab.kb))).rowcount == 2
        await db.execute(text("""UPDATE v5_documents SET created_at=now()-interval '10 days'
            WHERE document_id=:id"""), dict(id=lab.documents["2025年1月"]))
    original = s82_model.decision

    def select(state, case):
        result = original(state, case)
        if state["round"] == 1:
            result["arguments"].update(limit=8, kb_names=["云谷"])
        return result

    monkeypatch.setattr(s82_model, "decision", select)
    for count, case in (("一", "single"), ("两", "compare")):
        url = await submit(lab, f"查云谷最近{count}份经营月报的收入" + ("并算环比" if case == "compare" else ""), case=case)
        run, nodes = await finished(lab, url)
        expected = 1 if case == "single" else 2
        assert "350" in run["result"]["answer"] and len(run["result"]["refs"]) == expected
        second = next(s for role, s, _ in lab.model.calls[url[5:]] if role == "orchestrator" and s["round"] == 2)
        tool, = second["tools"]
        assert tool["output"]["limit"] == 8 and tool["output"]["required"] == expected
        assert "2025年1月" in second["documents"][0]["name"] and "报告期" in tool["output"]["basis"]
        assert "未授权" not in json.dumps(second, ensure_ascii=False)
        if case == "compare":
            branches = {n["agent"]["task_id"]: n for n in nodes}
            r1, r2 = branches["r1"], branches["r2"]
            assert max(r1["started_at"], r2["started_at"]) < r2["finished_at"] < r1["finished_at"]
            assert r1["finished_at"] <= branches["o3"]["started_at"]
            assert "25%" in run["result"]["answer"] and "280" in run["result"]["answer"]
    await retrieval_allowed(lab, False)
    try:
        url = await submit(lab, "查云谷最近一份经营月报的收入", case="single")
        run, nodes = await finished(lab, url)
        assert len(nodes) == 1 and run["result"]["kind"] == "clarify" and not run["result"]["refs"]
        assert "未授权" not in run["result"]["answer"]
    finally:
        await retrieval_allowed(lab, True)


@pytest.mark.parametrize("lab", [(("2024年6月", 401), ("2024年7月", "2024年7月 营业利润 73 万元。"))],
                         indirect=True)
async def test_profit_gap_does_not_use_revenue(lab, monkeypatch):
    from tests.fixtures import s82_model

    def select(state, case):
        if state["round"] == 1:
            return dict(action="CALL_TOOL", tool="select_documents", arguments=dict(limit=7, keywords=["经营月报"]))
        if not state["results"]:
            return dict(action="DELEGATE", tasks=[dict(role="research", documents=[d["id"]], goal="查营业利润")
                                                  for d in state["documents"]])
        available, = state["evidence"]
        assert "营业利润 73 万元" in available["text"] and any(r["gaps"] for r in state["results"])
        return dict(action="FINISH", answer=f"7月营业利润 73 万元 [{available['ref']}]。6月缺少利润依据，不能计算环比。")

    def research(state, case):
        if not state["tools"]:
            return dict(action="SEARCH", query="营业利润")
        profit = [e for e in state["evidence"] if "营业利润" in e["text"]]
        if not profit:
            return dict(action="FINISH", summary="缺少营业利润。", refs=[], gaps=["无法核实营业利润"])
        return dict(action="FINISH", summary="7月营业利润 73 万元。", refs=[profit[0]["ref"]], gaps=[])

    monkeypatch.setattr(s82_model, "decision", select)
    monkeypatch.setattr(s82_model, "research", research)
    url = await submit(lab, "比较2024年6月和7月的营业利润并计算环比。", case="compare")
    run, nodes = await finished(lab, url)
    result = run["result"]
    assert result["answer_status"] == "partial" and len(result["refs"]) == 1
    assert "73 万元" in result["answer"] and "401" not in result["answer"] and "%" not in result["answer"]
    assert [n["node_key"] for n in nodes].count("research") == 2
    assert all(n["node_key"] != "analysis" for n in nodes)


@pytest.mark.parametrize("case", ["scope", "dependency", "illegal", "tool", "citation", "duplicate", "budget"])
async def test_illegal_and_bounded(lab, case):
    path = await submit(lab, case=case)
    await wait(lab, path)
    run = await read(lab, path)
    nodes = await read(lab, path + "/nodes")
    roles = [n["node_key"] for n in nodes]
    assert not any(n["status"] == "running" for n in nodes)
    if case == "budget":
        assert roles == ["orchestrator"] * 5
    elif case == "duplicate":
        assert roles.count("research") == 1 and "analysis" not in roles
    else:
        codes = {"scope": "INVALID_AGENT_SCOPE", "dependency": "INVALID_AGENT_DEPENDENCY",
                 "illegal": "WORKFLOW_INVALID_OUTPUT", "tool": "WORKFLOW_INVALID_OUTPUT",
                 "citation": "INVALID_AGENT_CITATION"}
        assert run["status"] == "failed" and run["error_code"] == codes[case] and not run["result"]
        assert "research" not in roles and "analysis" not in roles
    if case in {"budget", "duplicate"}:
        assert run["status"] == "completed"
        final = await read(lab, path + "/nodes/" + nodes[-1]["execution_id"])
        assert final["outputs"]["gaps"] and ("上限" if case == "budget" else "重复") in final["outputs"]["reason"]
        if case == "duplicate":
            assert len(run["result"]["refs"]) == 1 and run["result"]["answer_status"] == "partial"
        else:
            assert not run["result"]["refs"] and run["result"]["answer_status"] == "insufficient"
    print(case, run["status"], run["error_code"], roles)


@pytest.mark.parametrize("case", ["one", "empty", "failure", "post_failure", "clarify"])
async def test_no_broadening_or_false_comparison(lab, case):
    path = await submit(lab, case=case)
    run, nodes = await finished(lab, path)
    assert not any(n["node_key"] == "analysis" for n in nodes)
    assert "20%" not in run["result"]["answer"]
    if case in {"failure", "post_failure"}:
        states = {n["agent"]["task_id"]: n["status"] for n in nodes}
        assert states["r1"] == "completed" and states["r2"] == "failed"
        assert len(run["result"]["refs"]) == 1 and "120" in run["result"]["answer"]
        assert run["result"]["answer_status"] == "partial"
        assert "100" not in run["result"]["answer"]
        if case == "post_failure":
            assert run["result"]["refs"] == [2]
            assert [item["ref"] for item in lab.model.calls[path[5:]][-1][1]["evidence"]] == [2]
    else:
        assert not any(n["node_key"] == "research" for n in nodes)
        assert run["result"]["kind"] == "clarify" and run["result"]["answer"]
        assert len(nodes) == 1 and run["result"]["refs"] == []


async def test_source_picker_preflight_and_frozen_scope(lab):
    docs = await read(lab, "sources?kind=only_documents&limit=1")
    assert docs["total"] == 2 and len(docs["items"]) == 1
    other = await read(lab, "sources?kind=only_documents&offset=1")
    assert {x["id"] for x in docs["items"] + other["items"]} == set(map(str, lab.documents.values()))
    assert (await read(lab, "sources?kind=only_kb"))["items"][0]["id"] == str(lab.kb)
    assert (await read(lab, "sources?kind=only_documents&q=未授权"))["total"] == 0
    doc = str(lab.documents["2026年11月"])
    for mode in ("workflow", "agents"):
        for kind, ids in [("only_documents", [doc]), ("only_kb", [str(lab.kb)])]:
            trial = dict(overrides=dict(OPTIONS, mode=mode), source_scope=dict(kind=kind, ids=ids))
            checked = (await lab.client.post("validate", json=trial)).json()
            assert checked["valid"] and checked["snapshot"]["source_scope"]["ids"] == ids
            trial["source_scope"]["ids"] = [*ids, str(uuid4())]
            denied = (await lab.client.post("validate", json=trial)).json()
            assert not denied["valid"] and denied["errors"][-1]["code"] == "SOURCE_SCOPE_UNAVAILABLE"
    key = str(uuid4())
    body = dict(question=SINGLE, overrides=dict(OPTIONS, mode="workflow"),
                source_scope=dict(kind="only_documents", ids=[doc]))
    path = await submit(lab, body=body, key=key)
    run, _ = await finished(lab, path)
    assert run["snapshot"]["source_scope"]["ids"] == [doc] and run["question"] == SINGLE
    assert (await read(lab, path + "/evidence/1"))["document_id"] == doc
    body["source_scope"]["ids"] = [str(lab.documents["2026年10月"])]
    conflict = await lab.client.post("runs", headers={"Idempotency-Key": key}, json=body)
    assert conflict.status_code == 409
    blocked, _ = await finished(lab, await submit(lab, body=body))
    assert blocked["result"]["kind"] == "clarification"


async def test_projection_revoked_before_final_delivery(lab):
    lab.model.pending.clear()
    lab.model.resume.clear()
    path = await submit(lab, SINGLE, case="stale")
    try:
        await asyncio.wait_for(lab.model.pending.wait(), timeout=25)
        evidence = await read(lab, path + "/evidence/1")
        projection = UUID(evidence["provenance"]["ranks"][0]["lexical_projection_id"])
        async with lab.factory.begin() as db:
            await db.execute(text("UPDATE v5_lexical_projections SET published=false WHERE projection_id=:id"),
                             dict(id=projection))
        try:
            lab.model.resume.set()
            await wait(lab, path)
        finally:
            async with lab.factory.begin() as db:
                await db.execute(text("UPDATE v5_lexical_projections SET published=true WHERE projection_id=:id"),
                                 dict(id=projection))
    finally:
        lab.model.resume.set()
    run = await read(lab, path)
    assert run["status"] == "failed" and run["error_code"] == "LEXICAL_NOT_PUBLISHED"
    assert not run["result"]
    assert (await events(lab, path))[-1]["kind"] == "run.failed"
    assert len(lab.model.calls[path[5:]]) == 5


@pytest.mark.parametrize("case", ["cancel", "lease", "revoke", "timeout"])
async def test_late_branch_fenced(lab, case):
    lab.model.pending.clear()
    lab.model.resume.clear()
    saved = lab.host.timeout
    if case == "timeout":
        lab.host.timeout = 5
    try:
        path = await submit(lab, case="pause")
        await asyncio.wait_for(lab.model.pending.wait(), timeout=15)
        assert sum(n["status"] == "running" for n in await read(lab, path + "/nodes")) == 2
        if case == "cancel":
            assert (await lab.client.post(path + "/cancel")).json()["status"] == "cancelled"
        if case == "lease":
            async with lab.factory.begin() as db:
                await db.execute(text("UPDATE v5_workflow_runs SET lease_until=now()-interval '1 minute' WHERE run_id=:id"),
                                 dict(id=UUID(path[5:])))
            async with lab.sessions.begin() as db:
                await maintain(db)
        if case == "revoke":
            await retrieval_allowed(lab, False)
        if case != "timeout":
            lab.model.resume.set()
        await wait(lab, path)
    finally:
        lab.host.timeout = saved
        lab.model.resume.set()
        if case == "revoke":
            await retrieval_allowed(lab, True)
    run = await read(lab, path)
    nodes = await read(lab, path + "/nodes")
    assert run["status"] == ("cancelled" if case == "cancel" else "failed")
    assert not run["result"]
    assert len(nodes) == 4 and all(n["status"] != "running" for n in nodes)
    assert len(lab.model.calls[path[5:]]) == 4
    assert (await lab.client.get(path + "/evidence/1")).status_code == 404
    feed = await events(lab, path)
    assert feed[-1]["kind"] == "run." + run["status"]
    assert sum(e["kind"] in {"node.cancelled", "node.failed"} for e in feed) == 2


async def test_managed_workbench_schemes(lab, monkeypatch):
    # Seed a legacy experiment whose display name happens to match a released mode.
    client = lab.client
    old = await client.post("schemes", json=dict(name="知识问答", config=dict(OPTIONS, mode="workflow")))
    assert old.status_code == 201
    old = old.json()
    legacy = dict(scheme_id=old["scheme_id"], expected_row_version=1)
    path = await submit(lab, question=SINGLE, body=dict(question=SINGLE, **legacy))
    history, _ = await finished(lab, path)

    monkeypatch.setenv("CDP_DEPLOYMENT_TARGET", "development")
    assert await read(lab, "schemes") == []
    assert (await client.get("schemes/" + old["scheme_id"])).status_code == 404
    assert (await client.post("validate", json=legacy)).status_code == 404
    assert (await client.post("runs", headers={"Idempotency-Key": str(uuid4())},
                              json=dict(question=SINGLE, **legacy))).status_code == 404
    assert (await client.post("schemes", json={"name": "E4"})).status_code == 409
    for mode, name in [("agents", "多智能体分析"), ("workflow", "知识问答")]:
        options = dict(OPTIONS, mode=mode)
        draft = await client.post("validate", json={"overrides": options})
        assert draft.status_code == 200 and draft.json()["valid"], draft.text
        assert draft.json()["snapshot"]["scheme_name"] == name
        assert draft.json()["snapshot"]["config"]["strategy"] == "strict_rag"
        body = dict(name=name, config=options)
        race = await asyncio.gather(*(client.post("schemes", json=body) for _ in range(2)))
        assert sorted(res.status_code for res in race) == [201, 409]
        saved, = [res.json() for res in race if res.status_code == 201]
        assert saved["config"]["thinking"] == "disabled" and saved["scheme_id"] != old["scheme_id"]
        route = "schemes/" + saved["scheme_id"]
        trial = dict(scheme_id=saved["scheme_id"], expected_row_version=1)
        other = "workflow" if mode == "agents" else "agents"
        assert (await client.post("validate", json={"overrides": options})).status_code == 409
        assert (await client.post("validate", json=dict(trial, overrides={"mode": other}))).status_code == 409
        assert (await client.post(route + "/copy", json=dict(name=name, row_version=1))).status_code == 409
        assert (await client.delete(route + "?row_version=1")).status_code == 409
        assert (await client.put(route, json=dict(body, row_version=1, config={"mode": other}))).status_code == 409
        updated = await client.put(route, json=dict(body, row_version=1, config=dict(options, context={"budget": 5000})))
        assert updated.status_code == 200 and updated.json()["row_version"] == 2
        assert (await client.post("validate", json=trial)).status_code == 409
        validate = await client.post("validate", json=dict(trial, expected_row_version=2))
        assert validate.status_code == 200 and validate.json()["valid"]
        assert validate.json()["snapshot"]["config"]["context"]["budget"] == 5000
    assert [r["name"] for r in await read(lab, "schemes")] == ["知识问答", "多智能体分析"]
    assert await read(lab, path) == history
    monkeypatch.undo()
    assert await read(lab, "schemes/" + old["scheme_id"]) == old

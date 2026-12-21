"""Controlled JSON decisions for acceptance. No stored Run, event or evidence payloads."""
import asyncio
import json
import re
from collections import defaultdict
from contextvars import ContextVar
from uuid import UUID, uuid4

from sqlalchemy import text

from app.schemas.chat import ChatResult
from app.services.model_calls import record_call_async

MULTI = "比较我能访问的最近两份经营月报的营业收入，计算环比并逐条注明出处"
REPLAN = "核对最近两份经营月报的营业收入，若上期数据不完整请补查，再计算环比并给出出处"
SINGLE = "最近一份经营月报中的营业收入是多少？"
FC = "列出我能访问的知识库"
GENERAL = "简单解释什么是环比"
INPUT = ContextVar("s82_prompt")
SEARCH = dict(action="SEARCH", query="营业收入")


def operands(evidence):
    results = []
    for item in evidence:
        match = re.search(r"(\d{4}年\d+月) 营业收入 (\d+) 万元", item["text"])
        if not match:
            continue
        period, value = match.groups()
        results.append(dict(ref=item["ref"], value=value, period=period, metric="营业收入", unit="万元"))
    return sorted(results, key=lambda row: tuple(map(int, re.findall(r"\d+", row["period"]))), reverse=True)


def research(state, case):
    if not state["tools"]:
        if case == "failure" and state["task_id"] == "r2":
            return dict(action="DELEGATE")
        if case == "replan" and state["task_id"] == "r2":
            return dict(action="SEARCH", query="unavailableRevenueTag")
        if case == "compare" and "补查" in state["goal"]:
            return dict(action="SEARCH", query="营业收入明细")
        return SEARCH
    if case == "post_failure" and state["task_id"] == "r2":
        assert state["evidence"]
        return dict(action="DELEGATE")
    values = operands(state["evidence"])
    if not values:
        return dict(action="FINISH", summary="检索未找到可核对的营业收入。", refs=[], gaps=["缺少上期营业收入"])
    value, = values
    return dict(action="FINISH", summary=f"{value['period']}营业收入为 {value['value']} 万元。",
                refs=[value["ref"]], gaps=[])


def analysis(state):
    if not state["tools"]:
        return dict(action="CALCULATE", operation="change_rate", operands=operands(state["evidence"]))
    result = state["tools"][-1]["output"]
    change = "变化率为" if result["result"].startswith("-") else "增长"
    return dict(action="FINISH", summary=f"两期单位一致，营业收入环比{change} {result['result']}{result['unit']}。",
                refs=result["refs"], gaps=[])


def decision(state, case):
    if case == "clarify":
        return dict(action="CLARIFY", answer="请指明统计期间和指标。")
    if case == "illegal":
        return dict(action="DELETE")
    if case == "tool":
        return dict(action="CALL_TOOL", tool="delete_documents", arguments={})
    if case == "scope":
        return dict(action="DELEGATE", tasks=[dict(role="research", goal="查询", documents=["d1"])])
    if case == "citation":
        return dict(action="FINISH", answer="没有证据支持 [42]")
    if case == "direct":
        return dict(action="FINISH", answer="环比是本期数值与紧邻上期数值相比的变化。")
    number = state["round"]
    if case in {"kb", "budget"}:
        if number == 1 or case == "budget":
            return dict(action="CALL_TOOL", tool="kb_query", arguments=dict(action="list", limit=number))
        records = state["tools"][-1]["output"]["items"]
        return dict(action="FINISH", answer="可访问的知识库有" + "、".join(row["name"] for row in records) + "。")
    if not state["tools"]:
        keyword = {"one": "2026年11月", "empty": "年度审计报告"}.get(case, "经营月报")
        return dict(action="CALL_TOOL", tool="select_documents",
                    arguments=dict(keywords=[keyword], limit=1 if case in {"single", "stale"} else 2,
                                   sort_by="created_at", sort_order="desc"),
                    plan=["按报告期选取授权月报", "核对收入和期间"] +
                         ([] if case in {"single", "stale"} else ["计算环比并列明出处"]))
    docs = state["documents"]
    if len(docs) < (1 if case in {"single", "stale"} else 2):
        return dict(action="CLARIFY", answer="请补充另一份可检索的月报。")
    if not state["results"] or case == "duplicate":
        targets = [dict(role="research", documents=[doc["id"]], goal="查找" + doc["name"] + "的营业收入和单位")
                   for doc in docs]
        if case == "dependency":
            targets[0]["depends_on"] = ["r8"]
        if case == "duplicate":
            targets = targets[:1]
        return dict(action="DELEGATE", tasks=targets)
    observations = state["results"]
    values = operands(state["evidence"])
    if case in {"compare", "replan"} and len(values) < len(docs):
        # Retry only a document with a real unresolved gap, and only once.
        for doc in docs:
            attempts = [item for item in observations if doc["id"] in item["documents"]]
            if len(attempts) == 1 and attempts[0]["gaps"] and not attempts[0]["refs"]:
                return dict(action="DELEGATE", reason="首次检索未找到上期收入，调整检索词补查。",
                            plan=["补查上期收入", "核算环比并列明出处"],
                            tasks=[dict(role="research", documents=[doc["id"]], goal="按营业收入指标补查上期",
                                        depends_on=[attempts[0]["task_id"]])])
    if not values:
        return dict(action="CLARIFY", answer="请补充披露营业收入的月报。")
    if len(values) == 1:
        value, = values
        note = " 上期数据不可用，不能计算环比。" if len(docs) > 1 else ""
        return dict(action="FINISH", answer=f"{value['period']}营业收入 {value['value']} 万元 [{value['ref']}]。" + note)
    reported = [item for item in observations if item["role"] == "analysis"]
    if not reported:
        deps = [item["task_id"] for item in observations if item["refs"]]
        return dict(action="DELEGATE", tasks=[dict(role="analysis", goal="核对两期口径并计算环比", depends_on=deps,
                                                   refs=[v["ref"] for v in values])])
    lines = [f"- {v['period']}营业收入 **{v['value']} 万元** [{v['ref']}]" for v in values]
    refs = "".join(f"[{v['ref']}]" for v in values)
    return dict(action="FINISH", answer="按文件名中的报告期倒序选取最近两份授权月报，期间以正文为准。\n\n"
                + "\n".join(lines) + "\n\n" + reported[-1]["summary"] + refs)


class Model:
    def __init__(self, corpus, *, browser=False):
        self.corpus = corpus
        self.browser = browser
        self.case = None
        self.calls = defaultdict(list)
        self.pending = asyncio.Event()
        self.resume = asyncio.Event()

    async def reverse(self, run_id):
        # r1 is held at the model boundary until r2 has independently committed its outcome.
        async with asyncio.timeout(20):
            while True:
                async with self.corpus.sessions() as db:
                    done = await db.scalar(text("""SELECT EXISTS(SELECT FROM v5_workflow_node_executions
                        WHERE run_id=:id AND node_key='research' AND round_no=2 AND finished_at IS NOT NULL)"""),
                                           dict(id=UUID(run_id)))
                if done:
                    return
                await asyncio.sleep(.08)

    async def invoke(self, model, request, params, invocation, **_):
        key, values = INPUT.get()
        question, state = values["query"], values.get("state")
        case = self.case or {GENERAL: "direct", FC: "kb", SINGLE: "single", REPLAN: "replan"}.get(question, "compare")
        self.calls[invocation.run_id].append((key, state, invocation.node_execution_id))
        if self.browser:
            await asyncio.sleep(.6)
        if key == "orchestrator":
            if case == "stale" and state["round"] == 3:
                assert state["evidence"]
                self.pending.set()
                await self.resume.wait()
            reply = decision(state, case)
        elif key == "research":
            task_id = state["task_id"]
            if case in {"pause", "lease"} and not state["tools"]:
                if task_id == "r2":
                    self.pending.set()
                await self.resume.wait()
            if not state["tools"] and case in {"compare", "replan", "failure", "post_failure"}:
                if task_id == "r1":
                    await self.reverse(invocation.run_id)
                elif task_id == "r2" and self.browser:
                    await asyncio.sleep(2)
            reply = research(state, case)
        elif key == "analysis":
            reply = analysis(state)
        else:
            reply = {
                "intent": dict(intent="rag_qa", action="answer", document_names=["经营月报 · 2026年11月.pdf"]),
                "rewrite": dict(queries=["营业收入"]),
                "evaluation": dict(coverage="sufficient", supporting_refs=[1], missing=[], conflicts=[]),
                "generation": "<answer>\n营业收入为 120 万元 [1]。",
                "verification": dict(status="passed", issues=[]),
                "direct": "环比是连续两期数值的对比。",
            }[key]
        if key == "generation" and invocation.graph_version == "s8.1":
            reply = reply.partition("\n")[2]
        content = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        # Meter synthetic token counts through the existing per-execution call context.
        usage = dict(input_tokens=20, output_tokens=10, total_tokens=30)
        await record_call_async(manager=self.corpus.engine, purpose="chat", provider_id="local",
                                model_name=model.model, latency_ms=10, estimated=True, success=True, **usage)
        return ChatResult(content=content, finish_reason="stop", provider_id="local", model=model.model,
                          model_id=None, request_id=uuid4(), usage=usage, latency_ms=10)

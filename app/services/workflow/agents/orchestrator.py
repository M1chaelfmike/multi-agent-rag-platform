"""Bounded dynamic LangGraph. Graph channels carry identifiers, never evidence or sessions."""
import logging
import operator
import re
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime as GraphRuntime
from langgraph.types import Send
from langsmith import tracing_context

from app.services.chat_gateway import JSONContentError
from app.services.model_registry import ModelError
from ..policies._model import OutputError
from ..interfaces import Halt, Scope
from ..inventory import inventory_intent, render_inventory
from ..policies.intent import Intent
from ..policies.verification import check_citations, cited_refs
from . import specialists
from .contracts import Report, Task, request_key
from .decisions import ACTIONS, Answer, Arguments, Assignment, Call, Delegate, Proposal
from .execution import Budget, Exhausted, SpecialistContext
from .selection import Selection


log = logging.getLogger(__name__)
_RESOURCE_PATHS = {
    "INVALID_AGENT_DEPENDENCY": "tasks[].depends_on",
    "INVALID_AGENT_SCOPE": "tasks[].documents",
    "INVALID_AGENT_REFERENCE": "tasks[].refs",
    "INVALID_AGENT_CITATION": "answer",
    "INVALID_TOOL_SCOPE": "arguments",
    "INVALID_SELECTION": "arguments",
    "EMPTY_SCOPE": "arguments",
    "SCOPE_CHANGED": "arguments",
}


def _diagnose(rt, ordinal, decision, error):
    if isinstance(error, Halt):
        if str(error) not in _RESOURCE_PATHS:
            return
        details = dict(stage="resource", code=str(error), path=_RESOURCE_PATHS[str(error)])
    else:
        details = error.diagnostic
    action = decision.action if decision else details.get("action")
    # All values are host identifiers, schema labels or constant codes.
    log.warning("agent_decision_rejected run=%s execution=%s round=%s action=%s stage=%s code=%s path=%s",
                rt.run_id, rt.current, ordinal, action if action in ACTIONS else "-",
                details["stage"], details["code"], details.get("path") or "$")


class Control(TypedDict):
    batch: list[str]
    finished: bool
    joined: Annotated[list[str], operator.add]


def dispatch(state: Control):
    if state["finished"]:
        return END
    return [Send("specialist", {"task_id": key}) for key in state["batch"]] or "orchestrator"


def distinct(items):
    return tuple(dict.fromkeys(items))


def display(report, ctx):
    detail = dict(summary=report.summary, refs=list(report.refs), gaps=list(report.gaps), tools=list(report.tools))
    if ctx.search_trace:
        detail["search_trace"] = ctx.search_trace
    return detail


class Orchestrator:
    def __init__(self, runtime):
        self.rt = runtime
        self.budget = Budget()
        self.round = 0
        self.plan = []
        self.tools = []
        self.resources = ()
        self.documents = {}
        self.candidates = []
        self.comparison = False
        self.source_scope = getattr(runtime, "source_scope", None) or dict(kind="auto", ids=[])
        self.tasks = {}
        self.reports = {}
        self.evidence = {}
        self.guards = {}
        self.seen = set()
        self.batch = []
        self.result = self.source = None
        self.selection_note = ""
        self.sort_field = ""

    @staticmethod
    @lru_cache(maxsize=1)
    def graph():
        graph = StateGraph(Control, context_schema=Orchestrator)

        async def decide(state: Control, runtime: GraphRuntime[Orchestrator]):
            flow = runtime.context
            if set(state["joined"]) != set(flow.tasks):
                raise Halt("INCOMPLETE_AGENT_BATCH")
            await flow.decide()
            return {"batch": flow.batch, "finished": flow.result is not None}

        async def specialist(state, runtime: GraphRuntime[Orchestrator]):
            key = state["task_id"]
            await runtime.context.execute_task(key)
            return {"joined": [key]}

        graph.add_node("orchestrator", decide)
        graph.add_node("specialist", specialist)
        graph.add_edge(START, "orchestrator")
        graph.add_conditional_edges("orchestrator", dispatch, ["orchestrator", "specialist", END])
        graph.add_edge("specialist", "orchestrator")
        return graph.compile()

    async def run(self):
        if self.rt.snapshot.config.mode != "agents":
            raise Halt("GRAPH_STATE_CONFLICT")
        with tracing_context(enabled=False):
            await self.graph().ainvoke({"batch": [], "joined": [], "finished": False},
                                       {"recursion_limit": 12, "max_concurrency": 3}, context=self)
        if self.result is None:
            raise Halt("MISSING_RESULT")
        await self.recheck()
        await self.rt.deliver(self.source, self.result, [])

    async def recheck(self):
        await self.rt.checkpoint(force=True)
        for guard in distinct(check for checks in self.guards.values() for check in checks):
            await guard()

    def handles(self, scope):
        return [key for key, doc in self.documents.items() if doc.document_ids[0] in scope.document_ids]

    def bind_documents(self, scope):
        """Issue run-local handles for live search pairs only. Metadata never enters evidence."""
        if len(scope.document_ids) > 8 or len(scope.document_ids) != len(scope.candidates):
            raise Halt("INVALID_SELECTION")
        matches = {m["document_id"]: m for m in scope.matches}
        catalogue = {row["document_id"]: row for row in scope.catalogue}
        for i, (doc, name) in enumerate(zip(scope.document_ids, scope.candidates), 1):
            pairs = tuple(r for r in scope.resources if r["document_id"] == doc and r.get("search"))
            if not pairs:
                raise Halt("EMPTY_SCOPE")
            handle = f"d{i}"
            self.documents[handle] = Scope(distinct(r["kb_id"] for r in pairs), (doc,), pairs, (name,))
            info = matches.get(str(doc), catalogue.get(doc, {}))
            self.candidates.append(dict(id=handle, name=name, document_id=str(doc),
                                        title=info.get("title") or name, filename=info.get("filename") or name,
                                        fields=info.get("fields", []), keywords=info.get("keywords", []),
                                        description=(info.get("description") or "")[:240] if info.get("fields") else ""))
        self.comparison = scope.comparison

    def coverage(self, refs):
        for handle, scope in self.documents.items():
            doc, = scope.document_ids
            tasks = [k for k, t in self.tasks.items() if t.role == "research" and doc in t.scope.document_ids]
            evidence = sorted(n for n, p in self.evidence.items() if p.evidence.document_id == doc)
            citations = [n for n in refs if n in evidence]
            yield dict(id=handle, document_id=str(doc), name=scope.candidates[0], tasks=tasks,
                       evidence=evidence, citations=citations,
                       missing=bool(self.result and self.comparison and not citations))

    def state(self):
        # Publish only accepted references. Discard all unreported or failed-branch material.
        return dict(
            round=self.round, remaining=5 - self.round, available_tasks=self.budget.tasks,
            plan=self.plan, tools=list(self.tools), source_scope=self.source_scope["kind"],
            documents=[{k: v for k, v in doc.items() if k != "document_id" and
                        (not self.tasks or k in ("id", "name", "title", "filename"))}
                       for doc in self.candidates],
            results=[dict(task_id=k, role=t.role, goal=t.goal, documents=self.handles(t.scope),
                          queries=list(self.reports[k].queries),
                          summary=self.reports[k].summary, refs=list(self.reports[k].refs),
                          gaps=list(self.reports[k].gaps),
                          calculations=[tool["output"] for tool in self.reports[k].tools
                                        if tool["name"] == "CALCULATE" and k in self.guards])
                     for k, t in self.tasks.items()],
            evidence=[dict(item.for_model(), document=next(k for k, v in self.documents.items()
                                                           if item.evidence.document_id in v.document_ids))
                      for _, item in sorted(self.evidence.items())],
        )

    async def call(self, decision, *, inventory=None):
        selection = Selection(self.rt.question, decision.arguments.subject)
        intent = decision.validated_intent(required=selection.required)
        fingerprint = intent.model_dump_json()
        if fingerprint in self.seen or decision.tool == "select_documents" and self.documents:
            raise Exhausted("DUPLICATE_AGENT_REQUEST")
        self.budget.spend()
        self.seen.add(fingerprint)
        await self.rt.checkpoint(force=True)
        if decision.tool == "select_documents":
            scope = await self.rt.resolve(intent, True, agent_selection=selection)
            resources = scope.resources
            if not scope.clarification:
                self.bind_documents(scope)
            field = {"created_at": "创建时间", "updated_at": "更新时间", "name": "名称"}[intent.sort_by]
            order = "倒序" if intent.sort_order == "desc" else "正序"
            if selection.by_period:
                field, order = "文件名中的报告期", "倒序"
            required = selection.required or len(intent.document_names) or None
            self.sort_field = field
            self.selection_note = f"按{field}{order}选取，当前可检索范围内选中 {len(self.documents)} 份。"
            basis = self.selection_note
            if scope.matches and not selection.by_time and not intent.time_range:
                basis = f"从授权范围匹配到 {len(self.documents)} 份候选资料。"
                self.selection_note = ""
            output = dict(basis=basis, documents=self.candidates,
                          limit=max(intent.limit, len(self.documents)), required=required)
            if scope.clarification or len(self.documents) < (required or 1):
                message = scope.clarification or (
                    self.selection_note + f"请补充文档或明确范围，所需数量为 {required or 1} 份。")
                output["clarification"] = message
                self.finish(message, clarify=True)
        else:
            facts = await self.rt.query(intent)
            resources, output = facts.resources, facts.public()
            if facts.clarification:
                output["clarification"] = facts.clarification
                self.finish(facts.clarification, clarify=True)
        self.resources += tuple(resources)
        record = dict(name=decision.tool, input=decision.arguments.model_dump(exclude_unset=True), output=output)
        # Expose the selection once in state.documents, without raw database IDs.
        if decision.tool == "select_documents":
            self.tools.append(dict(record, output={k: v for k, v in output.items() if k != "documents"}))
        else:
            self.tools.append(record)
        if inventory and not self.result:
            self.finish(render_inventory(inventory, facts))
        return record

    def assigned_scope(self, spec):
        if not self.reports.keys() >= set(spec.depends_on):
            raise Halt("INVALID_AGENT_DEPENDENCY")
        if spec.role == "research":
            scope = self.documents.get(spec.documents[0])
            if not scope or any(self.tasks[k].scope.document_ids != scope.document_ids for k in spec.depends_on):
                raise Halt("INVALID_AGENT_SCOPE")
            return scope
        available = {ref for k in spec.depends_on for ref in self.reports[k].refs}
        if not set(spec.refs) <= available:
            raise Halt("INVALID_AGENT_REFERENCE")
        evidence = [self.evidence[ref].evidence for ref in spec.refs]
        pairs = distinct((e.document_id, kb) for e in evidence for kb in e.kb_ids)
        docs = distinct(d for d, _ in pairs)
        names = tuple(s.candidates[0] for s in self.documents.values() if s.document_ids[0] in docs)
        return Scope(distinct(kb for _, kb in pairs), docs,
                     tuple(dict(document_id=d, kb_id=k, search=True) for d, k in pairs), names)

    def delegate(self, specs):
        # Validate the entire batch and reserve all assignments before any Send can start.
        reserved, keys = {}, set()
        for spec in specs:
            scope = self.assigned_scope(spec)
            fingerprint = (spec.role, scope.document_ids, request_key(spec.goal),
                           tuple(sorted(spec.refs)))
            if fingerprint in keys or fingerprint in self.seen:
                raise Exhausted("DUPLICATE_AGENT_REQUEST")
            keys.add(fingerprint)
            number = 1 + sum(t.role == spec.role for t in (*self.tasks.values(), *reserved.values()))
            key = spec.role[0] + str(number)
            refs, queries = tuple(spec.refs), ()
            if spec.role == "research" and spec.depends_on:
                # Only the host carries approved same-scope evidence forward. A new
                # query returning identical ranges can reuse the original references.
                refs = distinct(ref for k in spec.depends_on for ref in self.reports[k].refs)
                queries = distinct(q for k in spec.depends_on for q in self.reports[k].queries)
            reserved[key] = Task(key, spec.role, spec.goal, scope, tuple(spec.depends_on), refs, queries)
        self.budget.spend(len(specs), assignments=len(specs))
        self.tasks.update(reserved)
        self.seen.update(keys)
        self.batch = list(reserved)
        return [dict(task_id=k, role=t.role, goal=t.goal, documents=list(t.scope.candidates),
                     refs=list(t.refs), depends_on=[f"o{self.round}", *t.depends_on]) for k, t in reserved.items()]

    async def execute_task(self, key):
        task = self.tasks[key]
        child = self.rt.branch(self.resources)
        parent = f"o{self.round}"
        meta = dict(task_id=key, goal=task.goal, plan_version=self.round, parent_id=parent,
                    depends_on=[parent, *task.depends_on], refs=list(task.refs), documents=list(task.scope.candidates))
        await child.begin_agent(task.role, int(key[1:]), meta, task.scope.resources)
        guards = distinct(check for dep in task.depends_on for check in self.guards.get(dep, ()))
        ctx = SpecialistContext(child, task, self.budget, self.evidence, guards)
        try:
            report = await specialists.execute(task, ctx)
            if not set(report.refs) <= ctx.evidence.keys():
                raise Halt("INVALID_AGENT_REFERENCE")
            await ctx.recheck()
        except (Halt, ModelError) as exc:
            if str(exc) == "EXTERNAL_BUDGET_EXHAUSTED":
                raise
            # The failing branch contributes no evidence. Lease, session, and authorization
            # checks still apply to the terminal write and all subsequent decisions.
            from ..host import public_code
            code = public_code(exc)
            report = Report("任务未完成", gaps=(code,), tools=tuple(ctx.tools))
            await child.fail_agent(code, display(report, ctx), task.scope.resources)
        else:
            await child.done(display(report, ctx), resources=task.scope.resources)
            self.guards[key] = tuple(ctx.checks)
            self.evidence.update({ref: ctx.evidence[ref] for ref in report.refs})
        self.reports[key] = report

    def calculation_review(self, decision):
        # A proposed answer may already contain model arithmetic. Route only the
        # original cited inputs through the usual scheduler, never the draft.
        if (not isinstance(decision, Answer) or decision.action != "FINISH"
                or self.round >= 5 or not self.budget.tasks or self.budget.steps < 5
                or any(t.role == "analysis" for t in self.tasks.values())
                or not re.search(r"算|合计|占比|差额|比例|\b(?:calculate|sum|ratio|share|difference)\b",
                                 self.rt.question, re.I)
                or not re.search(r"\d\s*[%％]|[\d)]\s*[+×÷*/−]\s*\d|=\s*\**\d", decision.answer)
                or check_citations(decision.answer, self.evidence, required=True)):
            return decision
        refs = list(cited_refs(decision.answer))
        if not 1 <= len(refs) <= 150:
            return decision
        deps = [k for k, report in self.reports.items() if set(refs).intersection(report.refs)]
        if not deps or not set(refs) <= {ref for k in deps for ref in self.reports[k].refs}:
            return decision
        task = Assignment(role="analysis", depends_on=deps, refs=refs,
                          goal="按原问核对各项原值，去重后调用工具计算，保留口径与待核验说明。")
        return Delegate(action="DELEGATE", tasks=[task], plan=decision.plan,
                        reason="原问要求的计算尚未经工具核对，委派 Analysis 核实。")

    def finish(self, answer, *, clarify=False, limited=False):
        allowed = () if clarify else self.evidence
        if check_citations(answer, allowed, required=bool(allowed) and not limited):
            raise Halt("INVALID_AGENT_CITATION")
        refs = cited_refs(answer)
        if (self.tasks or self.documents) and not refs and not clarify and not limited:
            answer = "当前授权范围内没有足够的可核验证据。请补充资料或明确需要核对的指标。"
            limited = True
        if self.comparison and not clarify:
            missing = [row["id"] for row in self.coverage(refs) if not row["citations"]]
            if missing:
                if not limited and self.source_scope["kind"] == "only_documents":
                    # A comparison may attribute facts to the uncited target. Keep only
                    # the underlying scoped reports that support the delivered citations.
                    self.limited_answer("以下仅列出已有原文依据的内容。", cited=refs)
                    return
                limited = True
                answer = "未完成全部对比。" + "、".join(missing) + " 缺少可核验的原文引用。\n\n" + answer
        if self.selection_note and not clarify and self.sort_field not in answer:
            answer = self.selection_note + "\n\n" + answer
        for key, report in self.reports.items():
            if key not in self.guards:
                continue
            for tool in report.tools:
                if tool["name"] != "CALCULATE":
                    continue
                calc = tool["output"]
                if calc.get("warning") and set(refs).intersection(calc["refs"]) and "待核验" not in answer:
                    answer += "\n\n" + calc["warning"]
        self.source = ("RAG" if refs else "INSUFFICIENT_EVIDENCE" if limited or clarify
                       else "SYSTEM" if self.tools else "LLM")
        # Computing over a subset of available inputs cannot close a missing
        # research target. Only credit a successful follow-up with new material.
        resolved = {dep for key, task in self.tasks.items() for dep in task.depends_on
                    if self.tasks[dep].role == task.role and self.reports[key].refs
                    and not self.reports[key].gaps and (task.role == "analysis"
                    or set(self.reports[key].refs).difference(task.refs))}
        pending = any(report.gaps and key not in resolved for key, report in self.reports.items())
        status = "insufficient" if self.source == "INSUFFICIENT_EVIDENCE" else (
            "partial" if pending or limited else "answer")
        self.result = dict(kind="clarify" if clarify else "answer", answer=answer, refs=refs, answer_status=status)

    def limited_answer(self, note, *, cited=None):
        lines = [note]
        for key, task in self.tasks.items():
            report = self.reports[key]
            supported = (not report.gaps or bool(cited_refs(report.summary))) if cited is None else bool(
                set(report.refs).intersection(cited))
            if task.role == "research" and report.refs and supported:
                markers = "".join(f"[{ref}]" for ref in report.refs if ref not in cited_refs(report.summary))
                lines.append("- " + report.summary + markers)
                if report.gaps:
                    lines.append("未完成项包括" + "、".join(report.gaps) + "。")
        self.finish("\n\n".join(lines), limited=True)

    async def decide(self):
        self.round += 1
        rt = self.rt
        prior = f"o{self.round - 1}" if self.round > 1 else None
        meta = dict(task_id=f"o{self.round}", plan_version=self.round, parent_id=None,
                    depends_on=self.batch or ([prior] if prior else []), refs=sorted(self.evidence),
                    goal="规划与选择工具" if not prior else "汇总结果并决定下一步", documents=[
                        s.candidates[0] for s in self.documents.values()])
        self.batch = []
        await rt.begin_agent("orchestrator", self.round, meta, self.resources)
        if self.round == 1 and getattr(rt, "catalog_clause", None):
            self.budget.spend()
            await rt.load_catalog_clause()
        await self.recheck()
        decision = None
        output = dict(tools=[], tasks=[], refs=sorted(self.evidence), gaps=[],
                      source_scope={"kind": self.source_scope["kind"]})
        try:
            self.budget.spend()
            inventory = inventory_intent(rt.question) if self.round == 1 else None
            if inventory:
                decision = Call(action="CALL_TOOL", tool="kb_query",
                                arguments=Arguments(action=inventory.action, kb_names=inventory.kb_names, limit=inventory.limit))
            else:
                if self.round == 1 and self.source_scope["kind"] == "only_documents":
                    scope = await rt.resolve(Intent(intent="rag_qa", action="select_documents", limit=8), True)
                    self.resources = scope.resources
                    if scope.clarification or not scope.document_ids:
                        self.finish(scope.clarification or "请核对指定资料范围。", clarify=True)
                        output.update(action="CLARIFY", summary="需补充信息")
                        await rt.done(output, resources=self.resources)
                        return
                    if not set(map(str, scope.document_ids)) <= set(self.source_scope["ids"]):
                        raise Halt("SCOPE_CHANGED")
                    self.bind_documents(scope)
                    output["documents"] = self.candidates
                raw = await rt.chat("orchestrator", dict(query=rt.question, state=self.state()),
                                    resources=self.resources, retry_budget=self.budget, retry_guard=self.recheck)
                await self.recheck()
                decision = self.calculation_review(Proposal.parse(raw).value)
            self.plan = decision.plan or self.plan
            if not self.plan and isinstance(decision, Call):
                self.plan = ["查询当前授权范围并根据返回结果答复"]
            output.update(action=decision.action, plan=self.plan, reason=decision.reason)
            if isinstance(decision, Answer):
                self.finish(decision.answer, clarify=decision.action == "CLARIFY")
            elif self.round >= 5:
                raise Exhausted("AGENT_BUDGET_EXHAUSTED")
            elif isinstance(decision, Call):
                record = await self.call(decision, inventory=inventory)
                output.update(tools=[record], summary=record["output"].get("basis") or "已查询授权数据")
            elif isinstance(decision, Delegate):
                output.update(tasks=self.delegate(decision.tasks), summary=f"派发 {len(decision.tasks)} 项独立任务")
        except Exhausted as exc:
            note = ("相同条件的请求已执行，未重复调用。" if str(exc) == "DUPLICATE_AGENT_REQUEST"
                    else "已达到本次 Run 的执行上限，停止派发。")
            output.update(action="FINISH", reason=note, gaps=[note])
            self.limited_answer(note)
        except (OutputError, JSONContentError, Halt) as exc:
            _diagnose(rt, self.round, decision, exc)
            raise
        if self.result is not None:
            # The final answer becomes observable only after the delivery transaction.
            output.update(summary="需补充信息" if self.result["kind"] == "clarify" else "已汇总本次答复",
                          refs=self.result["refs"])
        if self.documents:
            output["coverage"] = list(self.coverage(self.result["refs"] if self.result else ()))
            output["gaps"].extend(f"{row['id']} 缺少可核验的原文引用。"
                                  for row in output["coverage"] if row["missing"])
        await rt.done(output, resources=self.resources)

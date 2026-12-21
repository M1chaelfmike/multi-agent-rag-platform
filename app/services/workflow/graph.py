"""Fixed LangGraph. Only control signals enter graph state, never sessions or document data."""
from dataclasses import asdict
from functools import lru_cache
from typing import TypedDict, get_args

from fastapi.encoders import jsonable_encoder
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime as GraphRuntime
from langsmith import tracing_context

from app.schemas.workflow import NodeKey
from .inventory import COUNTS, inventory_intent, render_inventory
from .matching import COMPARE
from .interfaces import Halt, RagAdapter, RagKey, Request, Scope
from .policies.intent import parse_intent, route
from .policies.rewrite import plan_queries
from .policies.verification import check_citations, cited_refs, verify


class Control(TypedDict):
    next_node: str
    round_no: int


EDGES = {
    "intent": ("route",),
    "route": ("system", "clarify", "unsupported", "direct", "rewrite"),
    "system": ("clarify", "rewrite", END),
    "rewrite": ("retrieval",),
    "retrieval": ("rerank",),
    "rerank": ("context",),
    "context": ("evaluation",),
    "evaluation": ("direct", "insufficient", "generation"),
    "generation": ("verification",),
    "verification": ("generation", "direct", END),
    "direct": (END,), "clarify": (END,), "unsupported": (END,), "insufficient": (END,),
}


class Workflow:
    def __init__(self, runtime, adapter: RagAdapter):
        self.runtime = runtime
        self.adapter = adapter
        self.question = runtime.question
        self.snapshot = runtime.snapshot
        self.config = self.snapshot.config
        self.intent = self.route = self.verdict = self.draft = None
        self.scope = Scope()
        self.refs = ()
        self.supporting = ()
        self.answer_status = None
        self.degraded = False
        self.round = 1
        self.previous = {}
        self.visited = set()
        self.source = None
        self.result = None
        self.clarification = None

    @staticmethod
    @lru_cache(maxsize=1)
    def graph():
        # Share the compiled topology only. Each invocation owns its sessions and data.
        graph = StateGraph(Control, context_schema=Workflow)
        graph.add_edge(START, "intent")

        def node(key):
            async def run(state: Control, runtime: GraphRuntime[Workflow]):
                flow = runtime.context
                if state["next_node"] != key or state["round_no"] != flow.round:
                    raise Halt("GRAPH_STATE_CONFLICT")
                following = await flow.execute(key)
                return {"next_node": following, "round_no": flow.round}
            return run

        for key, targets in EDGES.items():
            graph.add_node(key, node(key))
            graph.add_conditional_edges(key, lambda state: state["next_node"], {t: t for t in targets})
        return graph.compile()

    async def run(self):
        with tracing_context(enabled=False):
            await self.graph().ainvoke({"next_node": "intent", "round_no": 1},
                                       {"recursion_limit": 32}, context=self)
        if self.result is None:
            raise Halt("MISSING_RESULT")
        if "retrieval" in self.previous:
            await self.adapter.check_delivery(self.request(), self.runtime)
        if self.scope.comparison and self.source == "RAG":
            passages = self.previous["context"].context.references
            cited = {passages[n].anchor.scope.document_id for n in self.result["refs"]}
            missing = [name for doc, name in zip(self.scope.document_ids, self.scope.candidates)
                       if doc not in cited]
            if missing:
                self.result.update(answer_status="partial", missing_documents=missing)
        skipped = [key for key in get_args(NodeKey) if key not in self.visited]
        await self.runtime.deliver(self.source, self.result, skipped)

    async def execute(self, key):
        self.visited.add(key)
        rt = self.runtime
        number = self.round if key in ("generation", "verification") else 1
        if key == "rewrite" and self.config.rewrite_mode == "disabled":
            self.previous[key] = plan_queries(self.question, config=self.config)
            await rt.skip(key, "disabled")
            return "retrieval"
        if key == "rerank" and not self.config.rerank.enabled:
            # C2 applies TopN to the fused order. Its disabled path never invokes a model.
            disabled = await self.adapter.execute(key, self.request(), rt)
            self.previous[key] = disabled.data
            await rt.skip(key, "disabled")
            return "context"
        await rt.begin(key, number)
        if key in get_args(RagKey):
            return await self.rag(key)
        if key == "intent":
            self.intent = inventory_intent(self.question)
            if self.intent is None:
                source = getattr(self.snapshot, "source_scope", None)
                prompt = self.question
                if source and source.kind == "only_documents":
                    prompt += f"\n（用户已在界面指定 {len(source.ids)} 份文档，指代已明确，勿猜测文件名。）"
                self.intent = parse_intent(await rt.chat("intent", {"query": prompt}))
                if (source and source.kind == "only_documents" and len(source.ids) > 1 and COMPARE.search(self.question)
                        and self.intent.intent in {"document_compare", "clarification", "rag_qa"}):
                    self.intent = self.intent.model_copy(update=dict(intent="document_compare", action="compare",
                                                                    clarification=[]))
            await rt.done(self.intent.model_dump(mode="json"))
            return "route"
        if key == "route":
            source = getattr(self.snapshot, "source_scope", None)
            content = self.intent.intent in {"rag_qa", "document_summary", "document_compare"}
            self.route = route(self.intent, target_resolved=bool(content and source and source.kind == "only_documents"),
                               source_limited=bool(content and source))
            path = self.route.path
            if path == "rag":
                self.scope = await rt.resolve(self.intent, False)
                if self.scope.clarification:
                    self.clarification = self.scope.clarification
                    path = "clarify"
                elif not self.scope.kb_ids or not self.scope.document_ids:
                    raise Halt("EMPTY_SCOPE")
            if path == "stop":
                raise Halt("ROUTE_BLOCKED")
            await rt.done(dict(path=path, reason=self.route.reason, source_limited=self.route.source_limited,
                               kb_count=len(self.scope.kb_ids), document_count=len(self.scope.document_ids),
                               candidates=list(self.scope.candidates)), resources=self.scope.resources)
            return {"rag": "rewrite", "select_then_rag": "system"}.get(path, path)
        if key == "system":
            return await self.system()
        if key == "direct":
            fallback = self.source == "LLM_FALLBACK"
            answer = await rt.chat("direct", self.values(), fallback=fallback, resources=self.scope.resources)
            if verify(answer, (), rag=False, config=self.config).next_step != "accept":
                raise Halt("INVALID_DIRECT_ANSWER")
            if fallback and not answer.lstrip().startswith("未找到充分资料"):
                answer = "未找到充分资料，以下回答来自模型知识。\n\n" + answer
            self.source = "LLM_FALLBACK" if fallback else "LLM"
            self.result = dict(kind="answer", answer=answer, verification="not_applicable")
        elif key == "clarify":
            self.result = dict(kind="clarification", answer=self.clarification or
                               "请补充要查询的对象、范围或具体问题。", candidates=list(self.scope.candidates))
        elif key == "unsupported":
            self.result = dict(kind="unsupported", answer="当前只支持问答与只读查询，无法执行此操作。")
        elif key == "insufficient":
            self.source = "INSUFFICIENT_EVIDENCE"
            self.result = dict(kind="insufficient", answer="授权资料不足以支持该回答。")
        await rt.done(dict(result_ref="run.result", kind=self.result["kind"]))
        return END

    def values(self):
        return dict(query=self.question, intent=self.intent.model_dump(mode="json"))

    async def system(self):
        rt = self.runtime
        if self.route.path == "select_then_rag":
            self.scope = await rt.resolve(self.intent, True)
            self.clarification = self.scope.clarification
            await rt.done(dict(candidates=list(self.scope.candidates)), resources=self.scope.resources)
            if self.clarification:
                return "clarify"
            if not self.scope.document_ids or not self.scope.kb_ids:
                raise Halt("EMPTY_SCOPE")
            return "rewrite"
        facts = await rt.query(self.intent)
        if facts.clarification:
            self.clarification = facts.clarification
            await rt.done(dict(clarification=True))
            return "clarify"
        # P08 is optional and cannot select tools or supply missing facts.
        summarize = facts.items and any(word in self.question.casefold()
            for word in ("比较", "分析", "对比", "总结", "compare", "analyze", "summarize"))
        if self.intent.intent == "kb_query" and (self.intent.action in COUNTS or (
                self.intent.action in ("list", "count") and not summarize)):
            summarize = False
            answer = render_inventory(self.intent, facts)
        elif summarize:
            answer = await rt.chat("system", dict(query=self.question, results=facts.public()),
                                   resources=facts.resources)
            if check_citations(answer, (), required=False):
                raise Halt("INVALID_SYSTEM_ANSWER")
        else:
            answer = facts.answer()
        self.source = "SYSTEM"
        self.result = dict(kind="answer", answer=answer, verification="not_applicable")
        await rt.done(dict(facts=facts.public(), summarized=bool(summarize)), resources=facts.resources)
        return END

    def request(self):
        return Request(self.question, self.snapshot, self.intent, self.route, self.scope, self.round,
                       dict(self.previous), self.draft, self.verdict, self.refs, self.answer_status,
                       degraded=self.degraded)

    def may_fallback(self):
        return (self.config.allow_fallback and self.config.strategy != "strict_rag"
                and self.route.path == "rag" and not self.route.source_limited and not self.degraded)

    async def rag(self, key):
        step = await self.adapter.execute(key, self.request(), self.runtime)
        self.previous[key] = step.data
        following = EDGES[key][0]
        output = dict(step.display)
        self.degraded |= bool(step.degraded)
        if key == "context":
            self.refs = tuple(await self.runtime.register(step.evidence))
            output["refs"] = list(self.refs)
        elif key == "evaluation":
            value = step.evaluation
            if value is None or value.next_step not in {"generate", "insufficient", "fallback"}:
                raise Halt("EVALUATION_INCOMPLETE")
            following = {"generate": "generation", "insufficient": "insufficient", "fallback": "direct"}[value.next_step]
            if following == "direct" and not self.may_fallback():
                following = "insufficient"
            if following == "generation" and not self.refs:
                raise Halt("MISSING_CONTEXT")
            if following == "generation":
                if self.config.evaluation == "generation" and (
                        value.reason != "assess_in_generation" or value.context_refs != self.refs):
                    raise Halt("INVALID_CONTEXT_REFERENCES")
                if not value.allowed_refs or not set(value.allowed_refs).issubset(self.refs):
                    raise Halt("INVALID_SUPPORTING_REFERENCES")
                self.supporting = value.allowed_refs
            self.source = value.source
            output["decision"] = following
        elif key == "generation":
            if not step.draft or not step.draft.strip():
                raise Halt("EMPTY_DRAFT")
            self.draft = step.draft
            self.answer_status = step.answer_status
            output["draft"] = self.draft
        elif key == "verification":
            value = self.verdict = step.verification
            if value is None or value.round_no != self.round or value.next_step in ("stop", "assess"):
                raise Halt("VERIFICATION_INCOMPLETE")
            output = {"verification": jsonable_encoder(asdict(value)), "refs": list(self.supporting),
                      "answer_status": self.answer_status}
            if value.next_step == "correct" and self.config.failure_policy == "self_correction" and (
                    self.round <= self.config.max_corrections):
                self.round += 1
                following = "generation"
            else:
                following = END
                if value.next_step == "accept":
                    refusal = self.answer_status == "insufficient"
                    if (value.basic != "passed" or check_citations(self.draft, self.supporting, required=not refusal)
                            or self.config.semantic_verification and value.semantic != "passed"):
                        raise Halt("VERIFICATION_INCONSISTENT")
                    if refusal and self.may_fallback():
                        self.source = "LLM_FALLBACK"
                        following = "direct"
                    else:
                        self.source = "INSUFFICIENT_EVIDENCE" if refusal else "RAG"
                        self.result = dict(kind="insufficient" if refusal else "answer", answer=self.draft,
                                           refs=cited_refs(self.draft) if self.answer_status else list(self.supporting),
                                           verification=value.semantic, round_no=self.round)
                        if self.answer_status:
                            self.result["answer_status"] = self.answer_status
                else:
                    self.source = None
                    self.result = dict(kind="verification_failed", verification="failed", round_no=self.round,
                                       draft_available=value.next_step == "report")
        await self.runtime.done(output, resources=step.resources, degraded=step.degraded)
        return following

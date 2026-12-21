"""Bounded specialist tasks. Every model sees only its assigned resource projection."""

import logging
from dataclasses import replace
from typing import Annotated, Literal

from pydantic import Field, model_validator

from app.services.chat_gateway import JSONContentError
from app.services.multi_implementation_retrieval import RetrievalUnavailable
from ..interfaces import Halt
from ..nodes import context, retrieval
from ..policies._model import ModelOutput, OutputError, Ref, Text
from ..policies.rewrite import Query, QueryPlan
from ..policies.verification import check_citations
from .contracts import Card, Passage, Report, Task, request_key
from .decisions import action_error
from .execution import Exhausted
from .specialist_math import Calculate, Operand, calculate
from .specialist_rules import ANALYSIS_RULES, RESEARCH_RULES

__all__ = ["execute", "ANALYSIS_RULES", "RESEARCH_RULES"]


log = logging.getLogger(__name__)


class Search(ModelOutput):
    action: Literal["SEARCH"]
    query: Text = Field(max_length=512)


class Structure(ModelOutput):
    action: Literal["STRUCTURE"]


class Finish(ModelOutput):
    action: Literal["FINISH"]
    summary: Text = Field(max_length=3000)
    refs: list[Ref] = Field(max_length=150)
    gaps: list[Annotated[Text, Field(max_length=512)]] = Field(max_length=12)


ACTIONS = {"SEARCH": Search, "STRUCTURE": Structure, "CALCULATE": Calculate, "FINISH": Finish}


class Decision(ModelOutput):
    value: Search | Structure | Calculate | Finish = Field(discriminator="action")

    @model_validator(mode="before")
    @classmethod
    def wrap(cls, data):
        # Keep the shared JSON parser's duplicate-key and strict schema checks.
        return {"value": data}

    @classmethod
    def _schema_error(cls, exc, raw):
        return action_error(cls, exc, raw, ACTIONS, {"operands": Operand})


def _diagnose(ctx, task, turn, error, action=None, path=None):
    rt = getattr(ctx, "runtime", None)
    if isinstance(error, Halt):
        detail = dict(stage="resource", code=str(error))
    else:
        detail = error.diagnostic
        action = detail.get("action")
    # Parser paths are schema-derived. Gateway errors only identify the root.
    log.warning("specialist_decision_rejected run=%s execution=%s task=%s round=%s action=%s stage=%s code=%s path=%s",
                getattr(rt, "run_id", None), getattr(rt, "current", None), task.task_id,
                turn, action if action in ACTIONS else "-", detail["stage"], detail["code"],
                path or detail.get("path", "$"))


def _in_scope(task: Task, item):
    allowed = {(r["kb_id"], r["document_id"]) for r in task.scope.resources if r.get("search")}
    return (item.document_id in task.scope.document_ids and bool(item.kb_ids)
            and all(kb in task.scope.kb_ids and (kb, item.document_id) in allowed for kb in item.kb_ids))


def _assigned(task: Task, ctx) -> dict[int, Passage]:
    if task.role not in {"research", "analysis"} or task.role == "analysis" and not task.refs:
        raise Halt("INVALID_SPECIALIST_TASK")
    if task.role == "research" and not (task.scope.kb_ids and task.scope.document_ids and task.scope.resources):
        raise Halt("SPECIALIST_SCOPE_REQUIRED")
    evidence = {}
    for ref in task.refs:
        item = ctx.evidence.get(ref)
        if item is None or item.ref != ref or not _in_scope(task, item.evidence):
            raise Halt("SPECIALIST_REFERENCE_DENIED")
        evidence[ref] = item
    return evidence


async def _search(task, ctx, query, number, state, evidence, sections):
    # One query, one assigned scope, no recursive graph and no model-provided resource ids.
    plan = QueryPlan(ctx.question, (Query(f"q{number}", "rewrite", query),))
    async with ctx.node_context() as node:
        if (node.kb_ids != task.scope.kb_ids or node.document_ids != task.scope.document_ids
                or node.resources != task.scope.resources):
            raise Halt("SPECIALIST_SCOPE_CHANGED")
        search = await retrieval.retrieve(node, plan)
        ranked = await retrieval.rerank(node, search.data)
        prepared = await context.prepare(node, ranked.data, research_state=state)

    # Retain only the versioned search plan and provenance for subsequent checks.
    versioned = replace(search.data, inputs={})

    async def recheck():
        async with ctx.node_context() as fresh:
            await retrieval.recheck(fresh, versioned)

    await ctx.guard(recheck)
    await ctx.checkpoint()
    passages = prepared.data.context.passages
    if len(passages) != len(prepared.evidence) or any(not _in_scope(task, ev) for ev in prepared.evidence):
        raise Halt("SPECIALIST_SCOPE_CHANGED")
    # Remove C1's provisional [n], retain source notes and the exact quoted body.
    items = [(ev, passage.text.partition("\n")[2]) for ev, passage in zip(prepared.evidence, passages)]
    # Deduplicate only identical source versions, ranges and content within this task.
    # A later search may expose another portion of the same chunk.
    def identity(ev, body):
        return (ev.document_id, ev.source_version_id, ev.markdown_id, ev.build_id, ev.index_version_id,
                ev.chunk_id, tuple(ev.kb_ids), tuple((r.chunk_id, r.start, r.end)
                                                   for r in ev.provenance.chunk_ranges), body)

    seen = {identity(p.evidence, p.text): p.ref for p in evidence.values()}
    fresh = {}
    keys = []
    for pair, passage in zip(items, passages, strict=True):
        key = identity(*pair)
        keys.append(key)
        if key not in seen:
            fresh.setdefault(key, (pair, passage))
    numbered = await ctx.publish([pair for pair, _ in fresh.values()]) if fresh else ()
    for item, (key, (_, passage)) in zip(numbered, fresh.items(), strict=True):
        seen[key] = item.ref
        if passage.page_title and passage.page_card:
            pages = {page for part in passage.parts for page in part.pages}
            page = next(iter(pages)) if len(pages) == 1 else None
            item = replace(item, card=Card(passage.page_title, passage.page_card, page))
            ctx.evidence[item.ref] = item
        evidence[item.ref] = item
        sections[item.ref] = dict(ref=item.ref, truncated=passage.truncated,
                                  headings=list(dict.fromkeys(" / ".join(p.heading_path) for p in passage.parts
                                                              if p.heading_path)),
                                  pages=sorted({page for p in passage.parts for page in p.pages}))
    if hasattr(ctx, "search_trace"):
        # Keep ranking diagnostics out of the model's tool history. The evidence
        # registry already stores exact ranges and versions under the same ref.
        ctx.search_trace.append(dict(candidates=retrieval.rank_trace(ranked.data),
                                     refs=[seen[k] for k in keys]))
    return dict(refs=list(dict.fromkeys(seen[k] for k in keys)), mode=node.config.retrieval.mode,
                reranked=ranked.data.applied, degraded=search.degraded or ranked.degraded,
                passages=len(passages), new_passages=len(numbered), truncated=any(p.truncated for p in passages))


def _finish(reply, evidence, tools):
    refs = tuple(dict.fromkeys(reply.refs))
    if (not evidence.keys() >= set(refs)
            or check_citations("\n".join([reply.summary, *reply.gaps]), refs, required=False)):
        raise Halt("SPECIALIST_REFERENCE_DENIED")
    if refs and any(t["name"] == "CALCULATE" and not set(t["output"]["refs"]) <= set(refs) for t in tools):
        raise Halt("SPECIALIST_REFERENCE_REQUIRED")
    if not refs and not reply.gaps:
        raise Halt("SPECIALIST_GAP_REQUIRED")
    gaps = tuple(dict.fromkeys(reply.gaps))
    return Report(reply.summary, refs, gaps, tuple(tools))


async def execute(task: Task, ctx) -> Report:
    try:
        return await _run(task, ctx)
    except RetrievalUnavailable as exc:
        # Isolate transient read failures without swallowing ACL or version conflicts.
        if 500 <= exc.status < 600:
            raise Halt("SPECIALIST_RETRIEVAL_UNAVAILABLE") from None
        raise


async def _run(task: Task, ctx) -> Report:
    evidence = _assigned(task, ctx)
    tools, seen, sections = [], set(), {}
    remaining = 3
    turn = 0
    while True:
        turn += 1
        await ctx.checkpoint()
        state = dict(task_id=task.task_id, goal=task.goal, documents=list(task.scope.candidates),
                     evidence=[p.for_model() for p in evidence.values()],
                     tools=list(tools), remaining=remaining)
        if task.previous_queries:
            state["previous_queries"] = list(task.previous_queries)
        try:
            reply = Decision.parse(await ctx.chat(state)).value
        except JSONContentError as exc:
            _diagnose(ctx, task, turn, exc)
            raise
        except OutputError as exc:
            _diagnose(ctx, task, turn, exc)
            raise Halt("INVALID_SPECIALIST_DECISION") from None
        await ctx.checkpoint()
        if isinstance(reply, Finish):
            try:
                return _finish(reply, evidence, tools)
            except Halt as exc:
                _diagnose(ctx, task, turn, exc, reply.action,
                          "gaps" if str(exc) == "SPECIALIST_GAP_REQUIRED" else "refs")
                raise
        if (task.role == "analysis") != isinstance(reply, Calculate):
            exc = Halt("INVALID_SPECIALIST_DECISION")
            _diagnose(ctx, task, turn, exc, reply.action, "action")
            raise exc

        # At most three searches plus one structure read, or three calculations.
        key = (request_key(reply.query) if isinstance(reply, Search)
               else reply.model_dump_json())
        if not remaining or (reply.action, key) in seen:
            gap = "专业任务工具额度已用尽。" if not remaining else "已停止无新增条件的重复调用。"
            return Report(gap, tuple(evidence), (gap,), tuple(tools))
        seen.add((reply.action, key))
        try:
            await ctx.spend(reply.action, key)
        except Exhausted as exc:
            if str(exc) != "DUPLICATE_AGENT_REQUEST" or not evidence:
                raise
            # Do not turn a duplicate follow-up into a failed branch that
            # discards all earlier work. Retain the visible technical gap.
            gap = "已停止跨任务重复调用。"
            return Report(gap, tuple(evidence), (gap,), tuple(tools))
        await ctx.recheck()
        if isinstance(reply, Search):
            output = await _search(task, ctx, reply.query, 4 - remaining, state, evidence, sections)
            remaining -= 1
            if output.get("refs") and output.get("new_passages") == 0:
                remaining = 0
        elif isinstance(reply, Structure):
            output = dict(coverage="仅限已取回片段，不能证明全文覆盖。", items=list(sections.values()))
        else:
            try:
                output = calculate(reply, evidence, adjacent="环比" in ctx.question)
            except Halt as exc:
                _diagnose(ctx, task, turn, exc, reply.action, "operands[].ref")
                raise
            remaining -= 1
        tools.append(dict(name=reply.action, input=reply.model_dump(exclude={"action"}, exclude_none=True), output=output))
        if "gap" in output:
            # An unverifiable input cannot be rescued by an ungrounded model calculation.
            return Report("未完成计算。", tuple(output["refs"]), (output["gap"],), tuple(tools))

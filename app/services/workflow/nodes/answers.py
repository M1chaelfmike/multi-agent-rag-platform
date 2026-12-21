"""02, 06, 07 and 08. Decisions stay in B1, scheduling stays in B2."""

from dataclasses import asdict, replace

from app.services.model_registry import ModelError

from ..interfaces import Request, Step
from ..policies.evaluation import Evaluation, evaluate
from ..policies.rewrite import plan_queries
from ..policies.verification import verify
from .context import Prepared, generation_values
from .retrieval import recheck
from .runtime import NodeContext, NodeError, chat, technical


async def rewrite(ctx: NodeContext) -> Step:
    config = ctx.config
    raw = None
    failed = False
    if config.rewrite_mode != "disabled":
        try:
            raw = await chat(ctx, "rewrite", dict(
                query=ctx.question, intent=ctx.intent.intent,
                entities=ctx.intent.model_dump(mode="json", exclude={"intent"})),
                multi_query=config.rewrite_mode == "multi")
        except ModelError as exc:
            if not technical(exc):
                raise
            failed = True
    plan = plan_queries(ctx.question, raw, config=config, technical_failure=failed)
    return Step(resources=ctx.resources, data=plan, display=asdict(plan), degraded=plan.fallback_reason)


def _require_registered(request: Request, prepared: Prepared):
    if request.refs != tuple(prepared.context.references):
        raise NodeError("REFERENCE_ORDER_CHANGED")


async def evaluation(ctx: NodeContext, request: Request, prepared: Prepared) -> Step:
    _require_registered(request, prepared)
    private = await recheck(ctx, prepared.ranked.search)
    result = evaluate(request.route, prepared.scores, config=ctx.config)
    if result.next_step == "assess":
        raw = await chat(ctx, "evaluation", dict(query=ctx.question,
                         intent=ctx.intent.model_dump(mode="json"), context=prepared.context.preview),
                         restricted=private, retry_guard=lambda: recheck(ctx, prepared.ranked.search))
        await recheck(ctx, prepared.ranked.search)
        result = evaluate(request.route, prepared.scores, config=ctx.config, semantic=raw)
    if result.next_step == "fallback" and prepared.ranked.search.degraded:
        raise NodeError("DEGRADED_RETRIEVAL_INSUFFICIENT")
    return Step(resources=ctx.resources, data=result, evaluation=result, display=asdict(result))


def _supported(prepared: Prepared, result: Evaluation):
    refs = set(result.allowed_refs)
    if result.next_step != "generate" or not refs or not refs.issubset(prepared.context.references):
        raise NodeError("GENERATION_REQUIRES_EVIDENCE")
    return "\n\n".join(p.text for p in prepared.context.passages if p.ref in refs)


_STATUSES = {"<answer>": "answer", "<partial>": "partial", "<insufficient>": "insufficient"}
_TAGS = (*_STATUSES, *(f"</{name}>" for name in _STATUSES.values()))


def _body(text: str):
    for tag in _TAGS:
        text = text.replace(tag, "")
    return text


def split_answer(text: str):
    header, newline, body = text.partition("\n")
    status = _STATUSES.get(header.strip())
    if not newline or not status:
        raise NodeError("INVALID_ANSWER_STATUS")
    return status, _body(body)


def visible_delta(send):
    """Only release the Markdown after receiving a complete, valid first line."""
    header, tail = "", ""

    async def emit(text: str | None):
        nonlocal header, tail
        if text is None:
            if tail:
                await send(tail)
                tail = ""
            return
        if header is not None:
            header += text
            if "\n" not in header:
                if len(header) > 64:
                    raise NodeError("INVALID_ANSWER_STATUS")
                return
            _, text = split_answer(header)
            header = None
        # Some providers mirror the status as a closing tag, split across chunks.
        text = _body(tail + text)
        tail = ""
        start = text.rfind("<")
        if start != -1 and any(tag.startswith(text[start:]) for tag in _TAGS):
            tail, text = text[start:], text[:start]
        if text:
            await send(text)

    return emit


async def generate(ctx: NodeContext, request: Request, prepared: Prepared, result: Evaluation) -> Step:
    _require_registered(request, prepared)
    preview = _supported(prepared, result)
    correction = request.round_no > 1
    if correction and (not request.draft or not request.verification
                       or request.verification.next_step != "correct"
                       or request.verification.round_no != request.round_no - 1):
        raise NodeError("INVALID_CORRECTION_INPUT")
    issues = [asdict(i) for i in request.verification.issues] if correction else []
    values = generation_values(ctx, preview, request.draft if correction else None, issues,
                               coverage=result.coverage)
    private = await recheck(ctx, prepared.ranked.search)
    key = "correction" if correction else "generation"
    marked = ctx.snapshot.graph_version == "s8.1-f"
    emit = None
    if marked:
        # Do not pass facts from discarded passages back via the assessment.
        values["intent"].update(allowed_refs=list(result.allowed_refs), missing_count=len(result.missing),
                                conflict_count=len(result.conflicts))
        if ctx.delta:
            emit = visible_delta(ctx.delta)
            ctx = replace(ctx, delta=emit)
    supplement = (result.allow_supplement and not request.route.source_limited
                  and not request.degraded and not ctx.confidential and not private)
    draft = await chat(ctx, key, values, restricted=private, allow_supplement=supplement)
    await recheck(ctx, prepared.ranked.search)
    status, draft = split_answer(draft) if marked else (None, draft)
    if emit:
        await emit(None)
    return Step(resources=ctx.resources, data=draft, draft=draft, answer_status=status,
                display=dict(prompt=ctx.snapshot.prompt_ids[key], refs=list(result.allowed_refs),
                             answer_status=status))


async def verification(ctx: NodeContext, request: Request, prepared: Prepared, result: Evaluation) -> Step:
    _require_registered(request, prepared)
    preview = _supported(prepared, result)
    if request.draft is None:
        raise NodeError("DRAFT_REQUIRED")
    private = await recheck(ctx, prepared.ranked.search)
    options = dict(config=ctx.config, round_no=request.round_no, refusal=request.answer_status == "insufficient")
    verdict = verify(request.draft, result.allowed_refs, **options)
    if verdict.next_step == "assess":
        draft = dict(status=request.answer_status, body=request.draft) if request.answer_status else request.draft
        raw = await chat(ctx, "verification", dict(query=ctx.question, context=preview, draft=draft),
                         restricted=private, retry_guard=lambda: recheck(ctx, prepared.ranked.search))
        await recheck(ctx, prepared.ranked.search)
        verdict = verify(request.draft, result.allowed_refs, semantic=raw, **options)
    return Step(resources=ctx.resources, data=verdict, verification=verdict, display=asdict(verdict))

"""Node-local dependencies. The host owns transactions for callbacks, never for a whole node."""

from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, aclosing, asynccontextmanager
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from app.schemas.chat import GenerationOptions, InvocationContext, Message
from app.schemas.workflow import Snapshot
from app.services import chat_gateway, model_directory, model_egress
from app.services.model_registry import ModelError
from app.services.model_calls import call_context
from app.services.private_assets import Assets
from app.services.provider_configuration import provider_operation

from .. import configuration
from ..algorithms.context import TokenCounter
from ..history import check_resources
from ..interfaces import Halt
from ..policies.intent import Intent
from ..policies._model import OutputError
from ..output_retry import validate_output
from ..prompts import TEMPLATES, render_prompt


class NodeError(Halt):
    """Safe error code. A raised error must never become an empty retrieval."""


@dataclass(frozen=True, kw_only=True)
class NodeContext:
    api: Assets
    snapshot: Snapshot
    question: str
    intent: Intent | None
    kb_ids: tuple[UUID, ...]
    document_ids: tuple[UUID, ...]
    resources: tuple[dict, ...]
    explicit_documents: bool = False
    matches: tuple[dict, ...] = ()
    catalogue: tuple[dict, ...] = ()
    comparison: bool = False
    query_vectors: dict = field(default_factory=dict, compare=False, repr=False)
    confidential: bool
    checkpoint: Callable[[], Awaitable[None]]
    call: Callable[[], Awaitable[AbstractContextManager]]
    delta: Callable[[str], Awaitable[None]] | None = None
    counter: TokenCounter | None = None
    inherited_restriction: Callable[[], Awaitable[bool]] | None = None
    invocation: InvocationContext
    reserve_retry: Callable | None = None
    signal_retry: Callable[[], Awaitable[None]] | None = None
    rewrite_failure: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def config(self):
        return self.snapshot.config

    async def restriction(self):
        await self.checkpoint()
        if not self.kb_ids or not self.document_ids or not self.resources:
            raise NodeError("WORKFLOW_SCOPE_REQUIRED")
        async with self.api.transaction():
            await check_resources(self.api, self.resources)
            current = await model_egress.current_restriction(
                self.api.db, self.document_ids or (), self.kb_ids)
        inherited = await self.inherited_restriction() if self.inherited_restriction else False
        return self.confidential is not False or current is not False or inherited is not False


@asynccontextmanager
async def admitted(ctx: NodeContext, key: str):
    frozen = ctx.snapshot.bindings[key]
    purpose = "reranker" if key == "rerank" else "chat"
    async with provider_operation(fresh=True) as settings:
        async with ctx.api.transaction():
            model = await model_directory.select_business(
                ctx.api.db, settings, purpose, model_id=UUID(frozen["registry_id"]),
                affected_operation="kb_binding" if purpose == "reranker" else "agent_node")
            current = await configuration.binding(ctx.api.db, model)
            if "generation_capabilities" not in frozen:  # Pre-E5 snapshots
                current.pop("generation_capabilities", None)
            if current != {k: v for k, v in frozen.items() if k != "parameters"}:
                raise NodeError("WORKFLOW_BINDING_CHANGED")
        yield model


def messages(ctx: NodeContext, key: str, values: dict, **flags):
    template_id = ctx.snapshot.prompt_ids[key]
    business = ctx.config.nodes[key].prompt
    if TEMPLATES[template_id].key != key or not business:
        raise NodeError("WORKFLOW_PROMPT_MISMATCH")
    prompt = render_prompt(template_id, values, business=business, **flags)
    system = prompt.system
    if key in ("generation", "correction") and ctx.snapshot.graph_version == "s8.1-f":
        system += ("\n首行必须单独输出一个控制标记，第二行开始写 Markdown 正文，不得在正文重复标记。"
                   "\n<answer> 表示能回答核心问题，<partial> 表示只回答有据的部分并明确缺口，"
                   "<insufficient> 表示核心问题无法回答，只说明缺失条件或冲突。"
                   "判断依据限于本轮给出的编号证据。包括说明缺口在内，引用只能使用其中的原编号。")
    return (Message(role="system", content=system), Message(role="user", content=prompt.business))


def technical(exc: ModelError) -> bool:
    return str(exc) in {
        "PROVIDER_TIMEOUT", "PROVIDER_UNREACHABLE", "PROVIDER_RESPONSE_INVALID",
        "PROVIDER_HTTP_429", "PROVIDER_HTTP_500", "PROVIDER_HTTP_502", "PROVIDER_HTTP_503",
        "PROVIDER_HTTP_504", "CHAT_JSON_OUTPUT_INVALID", "CHAT_OUTPUT_TRUNCATED", "CHAT_OUTPUT_EMPTY",
        "RERANK_RESULT_INVALID", "RERANK_RESULT_INDEX_INVALID", "RERANK_RESULT_COUNT_INVALID",
        "RERANK_RESULT_SCORE_INVALID",
    }


async def chat(ctx: NodeContext, key: str, values: dict, *, restricted=False, retry_guard=None, **flags) -> str:
    request = messages(ctx, key, values, **flags)
    params = GenerationOptions.model_validate(ctx.snapshot.bindings[key]["parameters"])
    structured = (key in configuration.STRUCTURED and ctx.reserve_retry is not None
                  and not params.streaming and params.response_format.type == "json_object")
    logical_id = uuid4()
    attempt = 1
    try:
        while True:
            try:
                content = await _chat(ctx, key, request, params, logical_id, attempt, restricted, flags)
            except chat_gateway.JSONContentError as exc:
                if not structured or not ctx.reserve_retry(logical_id, attempt, exc):
                    raise
                code = exc.diagnostic["code"]
            else:
                if not structured:
                    return content
                try:
                    validate_output(key, content)
                except OutputError as exc:
                    if not ctx.reserve_retry(logical_id, attempt, exc):
                        if key == "rewrite":
                            # The normal P02 parser preserves its existing fallback and diagnostic.
                            return content
                        raise
                    code = exc.diagnostic["code"]
                else:
                    return content
            if retry_guard:
                await retry_guard()
            # Only a server-defined error class is added. The failed text never enters the prompt.
            hint = f"\n上次格式检查未通过（{code}）。按原结构重新生成一个 JSON 对象，只用规定字段并核对类型。"
            request = (request[0].model_copy(update={"content": request[0].content + hint}), request[1])
            attempt += 1
    except ModelError as exc:
        # Only technical errors from the existing allowlist can trigger P02 fallback.
        # The node still owns that decision. Do not turn access errors into retries.
        if key == "rewrite" and technical(exc):
            if isinstance(exc, chat_gateway.JSONContentError):
                ctx.rewrite_failure.update(exc.diagnostic, error_code=str(exc))
            else:
                stage = "gateway" if str(exc).startswith("CHAT_") else "provider"
                ctx.rewrite_failure.update(stage=stage, code=str(exc))
        raise


async def _chat(ctx, key, request, params, logical_id, attempt, restricted, flags):
    invocation = ctx.invocation
    if key in configuration.STRUCTURED:
        invocation = invocation.model_copy(update={"invocation_id": logical_id, "attempt": attempt})
    window = ctx.snapshot.bindings[key]["context_tokens"]
    count = ctx.counter or (lambda value: len(value.encode("utf-8")))
    if window and sum(count(m.content) for m in request) + (params.max_tokens or 0) + 64 > window:
        raise NodeError("WORKFLOW_CONTEXT_TOO_LONG")
    await ctx.checkpoint()
    async with admitted(ctx, key) as model:
        private = await ctx.restriction()
        # A late restriction also forbids a common-knowledge fallback via a local model.
        if (private or restricted) and (flags.get("fallback") or flags.get("allow_supplement")):
            raise NodeError(model_egress.DENIED)
        with model_egress.content_scope(private, restricted):
            model_egress.require_target(model.provider, model.endpoint)
            if attempt > 1:
                await ctx.signal_retry()
            with await ctx.call(), call_context(logical_id=logical_id, output_retry=attempt - 1):
                await ctx.checkpoint()
                if not params.streaming:
                    policy = {}
                    if key == "rewrite" and ctx.config.rewrite_mode != "disabled":
                        # Multi keeps the original. Other enabled modes request a single rewrite.
                        policy["_p02_query_limit"] = (
                            ctx.config.max_queries - 1 if ctx.config.rewrite_mode == "multi" else 1
                        )
                    result = await chat_gateway.invoke_chat(model, request, params, invocation, **policy)
                else:
                    result = None
                    async with aclosing(chat_gateway.stream_chat(model, request, params, invocation)) as stream:
                        async for event in stream:
                            await ctx.checkpoint()
                            if event["type"] == "content" and event["delta"] and ctx.delta:
                                for start in range(0, len(event["delta"]), 4096):
                                    await ctx.delta(event["delta"][start:start + 4096])
                            elif event["type"] == "completed":
                                result = event["result"]
    await ctx.checkpoint()
    if result is None or not result.content or not result.content.strip():
        raise ModelError("CHAT_OUTPUT_EMPTY")
    if result.finish_reason == "length":
        raise ModelError("CHAT_OUTPUT_TRUNCATED")
    if result.tool_calls or result.finish_reason != "stop":
        raise NodeError("WORKFLOW_CHAT_INCOMPLETE")
    return result.content

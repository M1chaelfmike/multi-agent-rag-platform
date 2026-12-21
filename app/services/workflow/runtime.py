"""Fresh authenticated sessions per transaction. Never serialize a cookie or a DB handle."""
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import dataclass, field
import json
import logging
from time import monotonic
from uuid import UUID

from app.schemas.chat import InvocationContext
from app.schemas.workflow import Snapshot
from app.services import model_egress
from app.services.private_assets import Assets
from .history import History, check_resources
from .interfaces import Halt
from .inventory import render_inventory, split_inventory
from .journal import Journal
from .output_retry import OutputRecovery
from .tools import query, resolve_scope

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Ticket:
    run_id: UUID
    actor: object
    token: str = field(repr=False)
    sessions: object = field(repr=False)


class Runtime:
    def __init__(self, ticket):
        self.ticket = ticket
        self.run_id = ticket.run_id
        self.current = None
        self.refs = ()
        self.pending = ""
        self.last_emit = 0
        self.last_check = 0
        self.node_started = None
        self.rewrite_failure = {}
        self.recovery = OutputRecovery()
        self.query_vectors = {}
        self.source_scope = {"kind": "auto", "ids": []}
        self.catalog_clause = self.catalog_facts = None
        self.stopped = False
        self._owner = None
        self._origin = ()

    def branch(self, origin=()):
        # Each task has its own node, timer and session factory calls. The host owns one stop fence.
        child = copy(self)
        child._owner = self
        # A delegated goal can derive from controller inputs. Keep their disclosure
        # restrictions without adding any of them to the specialist's query scope.
        child._origin = tuple(origin)
        child.current = child.node_started = None
        child.last_check = 0
        return child

    async def begin_agent(self, role, ordinal, meta, resources):
        async with self.transaction() as journal:
            await check_resources(journal.api, resources)
            self.current = await journal.begin_node(self.run_id, role, ordinal, inputs=meta, resources=resources)
            self.node_started = monotonic()
        self.key, self.number = role, ordinal
        self.last_check = 0

    async def fail_agent(self, code, display, resources):
        async with self.transaction() as journal:
            await check_resources(journal.api, resources)
            await journal.finish_node(self.run_id, self.current, "failed", outputs=self.recovery.outputs(self.current, display), resources=resources,
                                      reason=code, elapsed_ms=self.elapsed_ms())
        self.current = None

    @asynccontextmanager
    async def api(self):
        async with self.ticket.sessions() as db:
            yield Assets(db, self.ticket.actor, self.ticket.token, None)

    @asynccontextmanager
    async def transaction(self, *, terminal=False):
        if (self._owner or self).stopped and not terminal:
            raise Halt("EXECUTION_INTERRUPTED")
        async with self.api() as api:
            async with api.transaction(share_identity=True):
                yield Journal(api)
                if (self._owner or self).stopped and not terminal:
                    raise Halt("EXECUTION_INTERRUPTED")

    async def start(self):
        async with self.transaction() as journal:
            await journal.start(self.run_id)
            row = await journal.run(self.run_id, details=True)
            self.catalog_clause, self.question = split_inventory(row["question"])
            self.snapshot = Snapshot.model_validate(row["snapshot"])
            if self.snapshot.source_scope:
                self.source_scope = self.snapshot.source_scope.model_dump(mode="json")

    async def load_catalog_clause(self):
        # Do not feed counts or private names to a model. Keep them in the same node's ACL journal.
        self.catalog_facts = await self.query(self.catalog_clause)
        self.catalog_answer = render_inventory(self.catalog_clause, self.catalog_facts)

    async def heartbeat(self):
        async with self.transaction() as journal:
            await journal.heartbeat(self.run_id)

    async def checkpoint(self, *, force=False):
        if (self._owner or self).stopped:
            raise Halt("EXECUTION_INTERRUPTED")
        # Streaming deltas can arrive faster than a DB round trip. Writes always re-lock.
        if not force and monotonic() - self.last_check < 0.2:
            return
        async with self.transaction() as journal:
            if self.current:
                await journal._check(self.run_id, self.current)
            else:
                await journal._owned(self.run_id)
        self.last_check = monotonic()

    async def begin(self, key, number):
        inputs = {"question_ref": "run.question", "config_ref": "run.snapshot", "refs": list(self.refs)}
        if key == "verification" or key == "generation" and number > 1:
            inputs["draft_execution_id"] = str(self.generation_id)
        if key == "generation" and number > 1:
            inputs["verification_execution_id"] = str(self.verification_id)
        async with self.transaction() as journal:
            self.current = await journal.begin_node(self.run_id, key, number, inputs=inputs)
            self.node_started = monotonic()
        self.key, self.number = key, number
        self.last_check = 0
        if key == "intent" and self.catalog_clause:
            await self.load_catalog_clause()

    async def skip(self, key, status):
        async with self.transaction() as journal:
            await journal.begin_node(self.run_id, key, bypass=status, reason="CONFIG_DISABLED")

    def elapsed_ms(self):
        if self.node_started is not None:
            return round((monotonic() - self.node_started) * 1000)

    async def done(self, display, *, resources=(), degraded=None):
        await self.flush()
        if self.catalog_facts and self.key in ("intent", "orchestrator") and self.number == 1:
            resources = (*resources, *self.catalog_facts.resources)
            tool = dict(name="kb_query", input={"action": self.catalog_clause.action},
                        output=self.catalog_facts.public())
            display = dict(display, tools=[tool, *display.get("tools", [])])
        if self.key == "rewrite":
            display = dict(display)
            detail = display.pop("output_diagnostic", None)
            if degraded == "technical_failure":
                detail = self.rewrite_failure
            if degraded and detail:
                display["output_diagnostic"] = detail
                log.warning("workflow_rewrite_degraded run=%s execution=%s reason=%s diagnostic=%s",
                            self.run_id, self.current, degraded, json.dumps(detail))
        async with self.transaction() as journal:
            await check_resources(journal.api, resources)
            await journal.finish_node(self.run_id, self.current, "degraded" if degraded else "completed",
                                      outputs=self.recovery.outputs(self.current, display), resources=resources, reason=degraded,
                                      elapsed_ms=self.elapsed_ms())
        if self.key == "generation":
            self.generation_id = self.current
        elif self.key == "verification":
            self.verification_id = self.current
        self.current = None

    def reserve_retry(self, logical_id, attempt, exc, budget=None):
        return self.recovery.reserve(self.current, logical_id, attempt, exc, budget)

    async def signal_retry(self):
        async with self.transaction() as journal:
            await History(journal.api).authorized(self.run_id)
            await journal.signal(self.run_id, self.current, "node.retry", retry=1)

    async def call(self):
        async with self.transaction() as journal:
            return await journal.call(self.run_id, self.current)

    async def register(self, evidence):
        if self.refs or self.key != "context":
            raise Halt("INVALID_EVIDENCE_STAGE")
        async with self.transaction() as journal:
            refs = tuple([await journal.evidence(self.run_id, self.current, item) for item in evidence])
            if refs != tuple(range(1, len(refs) + 1)):
                raise Halt("REFERENCE_ORDER_CHANGED")
        self.refs = refs
        return refs

    async def delta(self, value):
        self.recovery.draft_started = True
        self.pending += value
        if len(self.pending) >= 1024 or monotonic() - self.last_emit >= 0.15:
            await self.flush()

    async def flush(self):
        while self.pending:
            async with self.transaction() as journal:
                await journal.signal(self.run_id, self.current, "node.delta", delta=self.pending[:4096])
            self.pending = self.pending[4096:]
            self.last_emit = monotonic()

    async def resolve(self, intent, selection, *, agent_selection=None):
        async with self.api() as api:
            return await resolve_scope(api, intent, select_recent=selection, agent_selection=agent_selection,
                                       source=self.snapshot.source_scope, question=self.question,
                                       profile_key=self.snapshot.config.retrieval.profile_key)

    async def query(self, intent):
        async with self.api() as api:
            return await query(api, intent, self.snapshot.source_scope)

    def invocation(self):
        return InvocationContext(graph_key="workflow", graph_version=self.snapshot.graph_version, run_id=str(self.run_id),
                                 node_key=self.key, node_execution_id=str(self.current), attempt=self.number)

    @asynccontextmanager
    async def node_context(self, request):
        from .nodes.runtime import NodeContext
        scope = request.scope
        if not scope.kb_ids or not scope.document_ids:
            raise Halt("EMPTY_SCOPE")
        # Even a disabled rerank can read the sealed search for its TopN projection.
        async with self.transaction() as journal:
            await journal._owned(self.run_id)
            await check_resources(journal.api, scope.resources)
            private = await model_egress.current_restriction(journal.db, scope.document_ids, scope.kb_ids)
        async with self.api() as api:
            ctx = NodeContext(api=api, snapshot=self.snapshot, question=self.question, intent=request.intent,
                kb_ids=scope.kb_ids, document_ids=scope.document_ids, resources=scope.resources,
                matches=scope.matches, comparison=scope.comparison, catalogue=scope.catalogue,
                query_vectors=self.query_vectors,
                explicit_documents=bool(request.intent.document_names or request.route.path == "select_then_rag"
                                        or self.source_scope["kind"] == "only_documents"
                                        or any("exact" in m["fields"] for m in scope.matches)),
                confidential=private, checkpoint=self.checkpoint, call=self.call,
                reserve_retry=self.reserve_retry, signal_retry=self.signal_retry,
                inherited_restriction=self.origin_restriction if self._origin else None,
                delta=self.delta if self.key == "generation" else None,
                invocation=self.invocation() if self.current else InvocationContext())
            if self.key == "rewrite":
                self.rewrite_failure = ctx.rewrite_failure
            yield ctx

    async def origin_restriction(self):
        return await self.restriction(self._origin)

    async def restriction(self, resources):
        async with self.transaction() as journal:
            await journal._check(self.run_id, self.current)
            await check_resources(journal.api, resources)
            docs = {UUID(str(r["document_id"])) for r in resources if r.get("document_id")}
            kbs = {UUID(str(r["kb_id"])) for r in resources if r.get("kb_id")}
            return await model_egress.current_restriction(journal.db, docs, kbs)

    async def chat(self, key, values, *, resources=(), retry_budget=None, **flags):
        from .nodes.runtime import NodeContext, chat

        runtime = self

        class BusinessContext(NodeContext):
            # P01/P07 have no RAG scope. P08 must recheck all tool-derived facts.
            async def restriction(self):
                return await runtime.restriction(tuple(resources) + runtime._origin)

        async with self.api() as api:
            ctx = BusinessContext(api=api, snapshot=self.snapshot, question=self.question,
                intent=None, kb_ids=(), document_ids=(), resources=resources, explicit_documents=False,
                confidential=False, checkpoint=self.checkpoint, call=self.call,
                reserve_retry=lambda *args: self.reserve_retry(*args, budget=retry_budget),
                signal_retry=self.signal_retry,
                delta=self.delta if key == "direct" else None, invocation=self.invocation())
            return await chat(ctx, key, values, **flags)

    async def deliver(self, source, result, skipped):
        if source == "RAG" and self.key != "orchestrator":
            # Keep each draft once. Only an accepted generation can supply the final answer.
            result = dict(result, answer_execution_id=str(self.generation_id))
            del result["answer"]
        if self.catalog_facts:
            if result.get("answer_execution_id"):
                result = dict(result, inventory=self.catalog_answer)
            elif result.get("answer"):
                result = dict(result, answer=self.catalog_answer + "\n\n" + result["answer"])
        async with self.transaction() as journal:
            await journal._owned(self.run_id)
            history = History(journal.api)
            await history.authorized(self.run_id)
            if self.key == "orchestrator" and result.get("refs"):
                await history.verify_current(self.run_id, result["refs"])
            for key in skipped:
                await journal.begin_node(self.run_id, key, bypass="skipped", reason="BRANCH_NOT_TAKEN")
            await journal.finish(self.run_id, source=source, result=result)

    async def fail(self, code):
        async with self.transaction(terminal=True) as journal:
            await journal._owned(self.run_id)
            while active := await journal._active(self.run_id):
                await journal.finish_node(self.run_id, active, "failed", reason=code,
                                          outputs=self.recovery.outputs(active),
                                          elapsed_ms=self.elapsed_ms() if active == self.current else None)
            await journal.finish(self.run_id, error_code=code)

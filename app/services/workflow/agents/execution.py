"""Each branch owns a runtime cursor. No sessions, passages or model input enter graph state."""
from dataclasses import dataclass, field

from ..history import check_resources
from ..interfaces import Halt, Request
from ..policies.intent import Intent, Route
from .contracts import Passage, Task


class Exhausted(Halt):
    pass


@dataclass
class Budget:
    # One charge per decision, direct tool, assignment, specialist turn and specialist tool.
    steps: int = 64
    tasks: int = 8
    requests: set[tuple] = field(default_factory=set)

    def spend(self, units=1, *, assignments=0):
        # All reservations happen on the host event loop, with no suspension point.
        if assignments > self.tasks or units > self.steps:
            raise Exhausted("AGENT_BUDGET_EXHAUSTED")
        self.steps -= units
        self.tasks -= assignments


class SpecialistContext:
    def __init__(self, runtime, task: Task, budget: Budget, evidence, checks):
        self.runtime, self.task, self.budget = runtime, task, budget
        self.question, self.snapshot = runtime.question, runtime.snapshot
        self.evidence = {ref: evidence[ref] for ref in task.refs}
        self.checks = list(checks)
        self.tools = []
        self.search_trace = []

    async def checkpoint(self):
        await self.runtime.checkpoint(force=True)

    async def spend(self, action=None, key=None):
        await self.checkpoint()
        if action in ("SEARCH", "CALCULATE"):
            fingerprint = (action, self.task.scope.document_ids, key)
            if fingerprint in self.budget.requests:
                raise Exhausted("DUPLICATE_AGENT_REQUEST")
            self.budget.requests.add(fingerprint)
        self.budget.spend()

    async def guard(self, callback):
        await callback()
        self.checks.append(callback)

    async def recheck(self):
        for check in self.checks:
            await check()

    async def chat(self, state):
        self.tools = list(state["tools"])
        await self.spend()
        await self.recheck()
        return await self.runtime.chat(self.task.role, dict(query=self.question, state=state),
                                       resources=self.task.scope.resources, retry_budget=self.budget,
                                       retry_guard=self.recheck)

    def node_context(self):
        if self.task.role != "research":
            raise Halt("SPECIALIST_TOOL_DENIED")
        scope = self.task.scope
        intent = Intent(intent="rag_qa", action="answer", document_names=list(scope.candidates),
                        source="only_documents")
        request = Request(self.question, self.snapshot, intent, Route("select_then_rag", "assigned", True),
                          scope, self.runtime.number, {})
        return self.runtime.node_context(request)

    async def publish(self, items):
        scope = self.task.scope
        if self.task.role != "research" or not self.checks:
            raise Halt("SPECIALIST_TOOL_DENIED")
        pairs = {(r["document_id"], r["kb_id"]) for r in scope.resources if r.get("search")}
        if any(not text or not ev.kb_ids or any((ev.document_id, k) not in pairs for k in ev.kb_ids)
               for ev, text in items):
            raise Halt("SPECIALIST_SCOPE_CHANGED")
        rt = self.runtime
        assigned = []
        async with rt.transaction() as journal:
            await check_resources(journal.api, scope.resources)
            for ev, text in items:
                ref = await journal.evidence(rt.run_id, rt.current, ev)
                assigned.append(Passage(ref, text, ev.model_copy(update={"ref": ref})))
        self.evidence.update({item.ref: item for item in assigned})
        return tuple(assigned)

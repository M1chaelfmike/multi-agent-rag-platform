"""Boundaries which need more than two specialists or no database."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.schemas.workflow import WorkflowConfig
from app.services.workflow.agents import specialists
from app.services.workflow.agents.contracts import Report, Task
from app.services.workflow.agents.decisions import Assignment, Proposal
from app.services.workflow.agents.execution import Budget, Exhausted, SpecialistContext
from app.services.workflow.agents.orchestrator import Orchestrator
from app.services.workflow.interfaces import Halt, Scope
from app.services.workflow.policies._model import OutputError
from app.services.workflow.prompts import render_prompt
from app.services.workflow.runtime import Runtime


@pytest.mark.parametrize("slot", ["A01", "A02", "A03"])
def test_custom_business_prompt_cannot_drop_original_or_scope(slot):
    values = dict(query="原问题", state={"goal": "仅核对批准的资料"})
    prompt = render_prompt(slot, values, business="自定义业务偏好")
    assert values["query"] in prompt.business and values["state"]["goal"] in prompt.business
    assert "自定义业务偏好" not in prompt.system
    assert prompt.system == render_prompt(slot, values).system


def scope(n):
    kb = uuid4()
    docs = tuple(uuid4() for _ in range(n))
    return Scope((kb,), docs, tuple(dict(kb_id=kb, document_id=d, search=True) for d in docs),
                 tuple(f"资料 {i}" for i in range(1, n + 1)))


def runner():
    rt = Runtime(SimpleNamespace(run_id=uuid4()))
    rt.question = "逐份核查公开资料"
    rt.snapshot = SimpleNamespace(graph_version="s8.2", config=WorkflowConfig(mode="agents"))
    rt.checkpoint = AsyncMock()
    rt.begin_agent = AsyncMock()
    rt.done = AsyncMock()
    rt.deliver = AsyncMock()
    return rt


@pytest.mark.asyncio
async def test_eight_tasks_have_three_slots_and_a_single_join(monkeypatch):
    active = peak = 0
    entered, completed = [], []
    rt = runner()
    rt.resolve = AsyncMock(return_value=scope(8))

    async def chat(role, values, **kwargs):
        state = values["state"]
        if state["round"] == 1:
            return dict(action="CALL_TOOL", tool="select_documents", arguments=dict(limit=8))
        if state["round"] == 2:
            return dict(action="DELEGATE", tasks=[
                dict(role="research", goal="核查", documents=[d["id"]]) for d in state["documents"]])
        assert len(completed) == 8 and not active
        assert [r["task_id"] for r in state["results"]] == [f"r{i}" for i in range(1, 9)]
        assert state["available_tasks"] == 0 and not state["evidence"]
        return dict(action="CLARIFY", answer="请指定所需的指标。")

    async def exercise(task, ctx):
        nonlocal active, peak
        assert not ctx.evidence and len(task.scope.document_ids) == 1
        entered.append(task.task_id)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(.02)
        completed.append(task.task_id)
        active -= 1
        return Report("仍需核对", gaps=("缺少指标",))

    rt.chat = chat
    monkeypatch.setattr(specialists, "execute", exercise)
    await Orchestrator(rt).run()
    assert len(set(entered)) == 8 and peak == 3
    assert rt.begin_agent.await_count == 11 and rt.done.await_count == 11
    assert rt.deliver.await_count == 1 and rt.deliver.await_args.args[1]["kind"] == "clarify"
    assert "请指定所需的指标" not in str(rt.done.await_args_list)


def research(handle="d1", **extra):
    return Assignment(role="research", goal="核查", documents=[handle], **extra)


@pytest.mark.asyncio
async def test_goal_rechecks_parent_confidentiality_without_broadening_search(monkeypatch):
    from app.services.workflow.nodes.runtime import NodeContext

    @asynccontextmanager
    async def transaction():
        yield

    assigned, other = scope(1), scope(1)
    child = runner().branch(assigned.resources + other.resources)
    child.restriction = AsyncMock(return_value=True)
    monkeypatch.setattr("app.services.workflow.nodes.runtime.check_resources", AsyncMock())
    local = AsyncMock(return_value=False)
    monkeypatch.setattr("app.services.workflow.nodes.runtime.model_egress.current_restriction", local)
    ctx = NodeContext(api=SimpleNamespace(db=object(), transaction=transaction), snapshot=child.snapshot,
                      question=child.question, intent=None, kb_ids=assigned.kb_ids,
                      document_ids=assigned.document_ids, resources=assigned.resources, confidential=False,
                      checkpoint=child.checkpoint, call=child.call, invocation=None,
                      inherited_restriction=child.origin_restriction)
    assert await ctx.restriction() is True
    assert local.await_args.args[1:] == (assigned.document_ids, assigned.kb_ids)
    child.restriction.assert_awaited_once_with(assigned.resources + other.resources)


def test_atomic_reservation_and_no_forward_dependencies():
    flow = Orchestrator(runner())
    flow.documents["d1"] = scope(1)
    for bad in (research("d2"), research(depends_on=["r1"])):
        with pytest.raises(Halt):
            flow.delegate([research(), bad])
        assert not flow.tasks and flow.budget.tasks == 8 and not flow.seen
    with pytest.raises(Exhausted):
        flow.delegate([research(), research()])
    assert flow.budget.tasks == 8 and not flow.batch
    flow.budget.steps = 0
    with pytest.raises(Exhausted):
        flow.delegate([research()])
    assert not flow.tasks and not flow.batch


def test_analysis_requires_each_reference_from_declared_dependencies():
    flow = Orchestrator(runner())
    flow.reports.update(r1=Report("一", (1,)), r2=Report("二", (2,)))
    spec = Assignment(role="analysis", goal="比较", refs=[2], depends_on=["r1"])
    with pytest.raises(Halt, match="INVALID_AGENT_REFERENCE"):
        flow.delegate([spec])
    assert not flow.tasks


@pytest.mark.asyncio
async def test_cross_task_dedup_and_disjoint_scopes():
    rt, shared, budget = runner(), scope(1), Budget()
    for number, authorized in enumerate((shared, scope(1)), 1):
        task = Task(f"r{number}", "research", "查询", authorized)
        await SpecialistContext(rt, task, budget, {}, ()).spend("SEARCH", "同一检索词")
    repeated = SpecialistContext(rt, Task("r3", "research", "再次查询", shared), budget, {}, ())
    with pytest.raises(Exhausted, match="DUPLICATE"):
        await repeated.spend("SEARCH", "同一检索词")
    assert budget.steps == 62


@pytest.mark.asyncio
async def test_cancelled_parent_fences_existing_child():
    rt = Runtime(SimpleNamespace(run_id=uuid4()))
    child = rt.branch()
    rt.stopped = True
    with pytest.raises(Halt, match="EXECUTION_INTERRUPTED"):
        await child.checkpoint(force=True)
    with pytest.raises(Halt, match="EXECUTION_INTERRUPTED"):
        await child.call()


@pytest.mark.parametrize("bad", [
    '{"action":"FINISH","action":"FINISH","answer":"duplicated"}',
    dict(action="FINISH", answer="x", tasks=[]),
    dict(action="CALL_TOOL", tool="kb_query", arguments=dict(action="list", actor_id="x")),
    dict(action="CALL_TOOL", tool="select_documents", arguments=dict(limit=True)),
    dict(action="DELEGATE", tasks=[dict(role="orchestrator", goal="loop")]),
    dict(action="DELEGATE", tasks=[dict(role="research", goal="x", documents=["d1","d2"])]),
    dict(action="DELEGATE", tasks=[dict(role="analysis", goal="x", refs=[1])]),
    dict(action="FINISH", answer="x", private_reasoning="hidden"),
])
def test_strict_action_shape(bad):
    with pytest.raises(OutputError):
        Proposal.parse(bad)

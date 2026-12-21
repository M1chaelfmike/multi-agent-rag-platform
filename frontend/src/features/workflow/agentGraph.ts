import type { AgentTask } from '../../api/workflows';
import { agentLabels, type AgentStep, type RunView, type Status } from './view';

export interface AgentNode extends AgentTask {
  parent: string | null;
  version: number;
  status: Status;
  step?: AgentStep;
}

const actions: Record<string, string> = {
  CALL_TOOL: '调用工具', DELEGATE: '委派任务', CLARIFY: '请求澄清', FINISH: '汇总回答',
};
const tools: Record<string, string> = {
  select_documents: '选择文档', kb_query: '查询知识库', document_query: '查询文档', task_query: '查询任务',
  model_query: '查询可用模型', SEARCH: '检索与上下文', STRUCTURE: '文档结构', CALCULATE: '受控计算',
};
export const toolName = (name: string) => Object.hasOwn(tools, name) ? tools[name] : name;
export const nodeTitle = (node: AgentNode) => agentLabels[node.role] + ' · ' + node.task_id;
export function decision(node: AgentNode) {
  const report = node.step?.report;
  if (report?.action === 'CALL_TOOL' && !report.tools?.length) return '未调用工具';
  if (report?.action === 'DELEGATE' && !report.tasks?.length) return '未派发任务';
  return report?.action && Object.hasOwn(actions, report.action) ? actions[report.action] : undefined;
}
export function nodeCaption(node: AgentNode) {
  const report = node.step?.report;
  if (report?.action === 'CALL_TOOL' && report.tools?.length) return report.tools.map(t => toolName(t.name)).join('、');
  if (report?.action === 'DELEGATE' && report.tasks?.length) {
    return report.tasks.length > 1 ? '并行委派 ' + report.tasks.length + ' 个任务'
      : '委派' + agentLabels[report.tasks[0].role].split(' · ')[0] + '任务';
  }
  return decision(node) || node.documents?.join('、') || node.goal;
}

function actual(step: AgentStep): AgentNode {
  const { parent_id: parent, plan_version: version, ...task } = step.meta;
  return { ...task, parent, version, role: step.role, step, status: step.status };
}

// Arrange each issued batch in the order committed by its parent decision. An intention
// alone has no execution, duration, tokens or tools. An abandoned intention stays visible.
export function agentLayers(run?: RunView): AgentNode[][] {
  const steps = [...run?.agentSteps ?? []].sort((a, b) =>
    a.meta.plan_version - b.meta.plan_version || (a.number ?? 0) - (b.number ?? 0));
  const assigned = new Map(steps.map(step => [step.meta.task_id, step]));
  const layers: AgentNode[][] = [];
  const ended = run && ['completed', 'failed', 'cancelled'].includes(run.status);
  for (const main of steps.filter(s => s.role === 'orchestrator')) {
    assigned.delete(main.meta.task_id);
    layers.push([actual(main)]);
    const batch: AgentNode[] = [];
    for (const task of main.report?.tasks ?? []) {
      const execution = assigned.get(task.task_id);
      batch.push(execution ? actual(execution) : {
        ...task, parent: main.meta.task_id, version: main.meta.plan_version,
        status: ended || steps.some(s => s.role === 'orchestrator' && (s.number ?? 0) > (main.number ?? 0))
          ? 'cancelled' : 'pending',
      });
      assigned.delete(task.task_id);
    }
    for (const [id, step] of assigned) {
      if (step.role !== 'orchestrator' && step.meta.parent_id === main.meta.task_id) {
        batch.push(actual(step));
        assigned.delete(id);
      }
    }
    if (batch.length) layers.push(batch);
  }
  // A reconnect may expose a child before the parent detail arrives.
  for (const step of assigned.values()) layers.push([actual(step)]);
  return layers;
}

export function incoming(node: AgentNode) {
  return [...new Set([...(node.parent ? [node.parent] : []), ...node.depends_on])];
}

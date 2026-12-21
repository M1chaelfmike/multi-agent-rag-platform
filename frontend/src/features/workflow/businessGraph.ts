import { elapsed, type NodeId, type Round, type RunView, type Settings } from './view';

export const business = {
  intent: { title: '01 意图识别', keys: ['intent', 'route', 'clarify', 'unsupported'] },
  rewrite: { title: '02 问题改写', keys: ['rewrite'] },
  retrieval: { title: '03 知识检索', keys: ['retrieval'] },
  context: { title: '04 重排与上下文', keys: ['rerank', 'context'] },
  generation: { title: '05 答案生成', keys: ['evaluation', 'generation', 'insufficient'] },
  verification: { title: '06 答案校验', keys: ['verification'] },
  system: { title: 'FC 只读查询', keys: ['system'] },
  direct: { title: '普通 Chat', keys: ['direct'] },
} as const satisfies Partial<Record<NodeId, { title: string; keys: readonly NodeId[] }>>;
export type BusinessId = keyof typeof business;
export const businessIds = Object.keys(business) as BusinessId[];
export function owner(key: NodeId) {
  return businessIds.find(id => (business[id].keys as readonly NodeId[]).includes(key));
}
export const substeps: Partial<Record<NodeId, string>> = {
  intent: 'P01 提取意图', route: '权限与路由', clarify: '请求澄清', unsupported: '能力边界',
  rewrite: 'P02 问题改写', retrieval: '召回与融合', rerank: '候选重排', context: '上下文构建',
  evaluation: '证据评估', generation: 'P04 生成与 P06 修正', insufficient: '证据不足',
  verification: '基础检查与 P05 校验', system: '只读工具与可选 P08', direct: 'P07 直接回答',
};

export function project(id: BusinessId, run?: RunView, settings?: Settings) {
  const keys: readonly NodeId[] = business[id].keys;
  const rows = keys.flatMap(key => (run?.steps[key] ?? []).map(step => ({ key, step })));
  const used = rows.filter(r => r.step.status !== 'skipped' && r.step.status !== 'pending');
  const last = used.at(-1);
  const current = last?.key ?? keys[0];
  const lastStep = last?.step;
  const config = run?.snapshot?.config ?? settings;
  const noRank = used.some(r => r.key === 'rerank' && r.step.status === 'disabled') || (!run && config?.rerank.enabled === false);
  const noRewrite = id === 'rewrite' && !run && config?.rewrite_mode === 'disabled';
  const step: Round = { status: noRewrite ? 'disabled' : rows.length ? 'skipped' : 'pending', ...lastStep };
  const measured = used.filter(r => r.step.status !== 'disabled').map(r => r.step.detail?.elapsed_ms);
  if (measured.length > 1) step.duration = measured.every(ms => ms != null) ? elapsed(measured.reduce((a, b) => a + b, 0)) : undefined;
  if (id === 'context') {
    if (current === 'rerank' && step.status === 'disabled') step.status = 'pending';
    if (step.status === 'completed' && used.some(r => r.step.status === 'degraded')) step.status = 'degraded';
  }
  if (id === 'verification' && run?.steps.rejected?.length) step.status = 'failed';
  let hint = last ? substeps[current] : '';
  if (current === 'evaluation') {
    hint = config?.evaluation === 'generation' ? '程序检查 · 跳过 P03' : lastStep?.model ? 'P03 证据评估' : '证据评估';
    if (run?.source === 'LLM_FALLBACK') hint = '未生成 · 已回退';
  }
  if (id === 'generation' && !last) hint = config?.evaluation === 'generation' ? 'P04 判断可答性' : '评估与生成';
  if (current === 'generation') hint = (step.number ?? 1) > 1 ? 'P06 修正' : 'P04 生成';
  if (current === 'generation' && run?.answerStatus === 'insufficient') hint = '证据不足';
  if (current === 'insufficient') hint = '证据不足 · 未生成';
  if (id === 'context' && noRank) hint = '跳过重排 · 构建上下文';
  if (id === 'direct' && run?.source === 'LLM_FALLBACK') hint = 'P07 检索回退';
  if (id === 'verification' && config && !config.semantic_verification) hint = '仅基础检查';
  if (id === 'verification' && step.status === 'failed') hint = '校验未通过';
  if (step.status === 'skipped') hint = '';
  if (step.status === 'failed' && step.error) hint = step.error;
  if (step.status === 'cancelled') hint = '执行已停止';
  if (current === 'evaluation' && step.status === 'completed' && !lastStep?.detail?.outputs && run?.status === 'running') hint = '评估完成';
  if (id === 'system' && last?.step.detail?.outputs && !last.step.model) hint = '只读工具 · 直接格式化';
  return { step, current, hint };
}

import { slots, agentRoles, nodes, type Catalog, type NodeId, type RunView, type Settings, type Status } from '../../../src/features/workflow/view';
import type { WorkbenchProps } from '../../../src/features/workflow/WorkflowWorkbench';

function perSlot<T>(value: T) {
  return Object.fromEntries([...slots, ...agentRoles].map(node => [node, value])) as Record<typeof slots[number], T>;
}
export const settings: Settings = {
  schema_version: 1, chat_model_id: 'a', reranker_model_id: null,
  nodes: { intent: { model_id: null, prompt: '分析 {{query}}', temperature: 0.2, max_tokens: 512 } },
  rewrite_mode: 'original_rewrite', max_queries: 3,
  retrieval: { mode: 'hybrid', top_k: 20, fusion: 'rrf', rrf_k: 60, hybrid_rrf_k: 60, candidate_limit: 50, profile_key: null },
  rerank: { enabled: true, model_id: null, query: 'original', top_n: 5, threshold: null, allow_degraded: false },
  context: { neighbors: true, before: 1, after: 1, budget: 8192, order: 'relevance' },
  evaluation: 'hybrid', no_score: 'llm', strategy: 'rag_first', streaming: true, allow_fallback: true,
  semantic_verification: true, failure_policy: 'self_correction', max_corrections: 1,
};
export const catalog: Catalog = {
  graph_version: 's8.1', executor_available: false, defaults: settings, nodes: [], events: [],
  modes: ['hybrid', 'dense'], profiles: [], variables: perSlot(['query']), prompts: perSlot('处理 {{query}}'),
  generation_defaults: { generation: [0.3, 2048] }, inherits: { correction: 'generation', system: 'direct' },
  prompt_ids: { intent: 'P01', rewrite: 'P02', evaluation: 'P03', generation: 'P04', verification: 'P05', correction: 'P06', direct: 'P07', system: 'P08',
    orchestrator: 'A01', research: 'A02', analysis: 'A03' },
  models: ['a', 'b', 'rank'].map(id => ({ id, purpose: id === 'rank' ? 'reranker' : 'chat', display_name: 'Model ' + id,
    model: id, provider: 'test', default: false, context_tokens: null, dimension: null })),
};
const question = '实验使用了多少条训练样本？';
const scheme = '论文问答';
const ragPath: NodeId[] = ['intent', 'route', 'rewrite', 'retrieval', 'rerank', 'context', 'evaluation', 'generation', 'verification', 'final'];
function path(id: string, route: NodeId[], status: Status = 'completed'): RunView {
  const run: RunView = {
    id, question, scheme, started: '12-19 15:20', status, evidence: [],
    steps: {}, links: [], duration: '2.84 s', inputTokens: 1480, outputTokens: 185,
  };
  for (const node of nodes) run.steps[node] = [{ status: 'skipped' }];
  route.forEach((node, index) => {
    const state = index === route.length - 1 ? status : 'completed';
    const model = slots.some(item => item === node) ? 'Chat A' : node === 'rerank' ? 'Rank A' : undefined;
    run.steps[node] = [{ status: state, duration: '216 ms', model }];
    if (index) run.links.push({ from: route[index - 1], to: node, status: state });
  });
  return run;
}
export const rag = path('rag', ragPath);
rag.source = 'RAG';
rag.answer = '实验使用了 8,000 条训练样本。[1]';
rag.evidence = [{ id: 'e1', citation: 1, document: '实验报告', location: '数据集 · 第 4 页',
  excerpt: '训练集共包含 8,000 条样本。', trace: '文档 A · MarkdownVersion 2 · ChunkBuild B · Chunk 5', canLocate: true }];
rag.steps.retrieval = [{ status: 'completed', input: question, output: '1 条候选', duration: '90 ms',
  safeJson: '{"count":1}', candidates: [{ evidenceId: 'e1', source: 'Q1 · Dense', rank: 2, score: 0.82, fusionRank: 1 }] }];
export const system = path('system', ['intent', 'route', 'system', 'final']);
system.question = '我能访问哪些知识库？';
system.source = 'SYSTEM';
system.answer = '可访问论文库。';
export const fallback = path('fallback', [...ragPath.slice(0, 7), 'direct', 'final']);
fallback.source = 'LLM_FALLBACK';
fallback.question = '什么是注意力机制？';
fallback.answer = '注意力机制对输入加权。';
fallback.verification = '证据检查 N/A';
fallback.steps.evaluation = [{ status: 'degraded' }];
export const bypass = path('bypass', ragPath);
bypass.steps.rerank = [{ status: 'disabled' }];
export const failure = path('failure', ['intent'], 'failed');
failure.error = '模型调用失败';
failure.steps.intent = [{ status: 'failed', error: failure.error }];
export const cancelled = path('cancel', ragPath.slice(0, 4), 'cancelled');
export const retry = path('retry', [...ragPath.slice(0, 9), 'generation'], 'retry');
retry.evidence = rag.evidence;
retry.source = 'RAG';
retry.steps.final = [{ status: 'pending' }];
retry.steps.verification = [{ status: 'failed', issues: ['样本数与证据不一致'] }];
retry.steps.generation = [
  { status: 'completed', input: question, output: '共 800 条', calls: 1, duration: '350 ms' },
  { status: 'retry', input: '核对样本数', output: '实验使用了', model: 'Chat B', duration: '86 ms' },
];
retry.draft = '实验使用了';
export const preview: WorkbenchProps = {
  schemes: [{ id: 's', name: scheme, createdAt: '12-18 10:00', updatedAt: '12-19 15:12', createdBy: '管理员', updatedBy: '管理员' }],
  draft: { id: 's', name: '知识问答', version: 2, settings }, question, catalog, run: retry, history: [rag, system], running: true,
  onChange() {}, onMode() {}, onSave() {}, onHistory() {}, onQuestion() {}, onRun() {}, onStop() {},
};

// Offline browser examples. These stay outside the application bundle.
export const streaming = path('streaming', ragPath.slice(0, 8), 'running');
streaming.steps.final = [{ status: 'pending' }];
streaming.steps.verification = [{ status: 'pending' }];
streaming.draft = '### 实验数据集\n\n根据报告，训练集包含 **8,000 条样本** [1]。验证集';
streaming.evidence = rag.evidence;
streaming.source = 'RAG';

export const report: RunView = {
  ...rag, id: 'report', verification: '基础检查与语义校验通过',
  evidence: [
    { ...rag.evidence[0], excerpt: '训练集 8,000 条，验证集 1,000 条，测试集 1,000 条。' },
    { ...rag.evidence[0], id: 'e2', citation: 2, location: '附录 A · 第 12 页',
      excerpt: '划分比例为 8∶1∶1。', trace: '文档 A · MarkdownVersion 2 · ChunkBuild B · Chunk 18' },
  ],
  answer: [
    '## 数据集划分 · Dataset split',
    '实验使用 **8,000 条训练样本**，占全部样本的 *80%*。[1]',
    '',
    '| 数据集 | 样本数 | 占比 | 依据 |',
    '| --- | --- | --- | --- |',
    '| 训练集 Train | 8,000 | 80% | [1] |',
    '| 验证集 Validation | 1,000 | 10% | [1] |',
    '| 测试集 Test | 1,000 | 10% | [1] |',
    '',
    '### 比例核算',
    '- 样本总数 N = 8,000 + 1,000 + 1,000 = 10,000',
    '- 训练占比 p = 8,000 ÷ 10,000 × 100% = **80%**，与附录中的 `8:1:1` 一致。[2]',
    '',
    '```python', 'train_ratio = 8_000 / (8_000 + 1_000 + 1_000)', '```',
  ].join('\n'),
  steps: {
    ...rag.steps,
    retrieval: [{
      status: 'completed', duration: '186 ms', input: question,
      output: '两条查询命中 3 个片段，按证据身份去重后保留 2 个候选。\n融合方式为 RRF，k = 60。',
      candidates: [
        { evidenceId: 'e1', source: 'Q1 · Hybrid', rank: 1, score: 0.93, fusionRank: 1, fusionScore: 0.0325, rerankRank: 1, rerankScore: 0.96 },
        { evidenceId: 'e1', source: 'Q2 · Hybrid', rank: 2, score: 0.87, fusionRank: 1, fusionScore: 0.0325, rerankRank: 1, rerankScore: 0.96 },
        { evidenceId: 'e2', source: 'Q2 · Hybrid', rank: 1, score: 0.91, fusionRank: 2, fusionScore: 0.0164, rerankRank: 2, rerankScore: 0.82 },
      ],
    }],
    generation: [retry.steps.generation![0], { status: 'completed', input: '核对样本数，保留文档引用。',
      output: '实验使用了 8,000 条训练样本。[1]', model: 'Chat B', duration: '418 ms', calls: 1, inputTokens: 722, outputTokens: 86 }],
    verification: [retry.steps.verification![0], { status: 'completed', duration: '205 ms', model: 'Chat A', output: '校验通过' }],
  },
  links: [...rag.links, { from: 'verification', to: 'generation', status: 'completed' }],
};

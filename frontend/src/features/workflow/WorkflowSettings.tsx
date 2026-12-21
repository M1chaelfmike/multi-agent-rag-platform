import { useEffect, useRef, useState } from 'react';
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Divider,
  FormControlLabel, MenuItem, Stack, Switch, TextField, Typography,
} from '@mui/material';
import { workflows, type ChatOptions, type PromptKey, type ReasoningOptions } from '../../api/workflows';
import { agentDuties, agentLabels, agentRoles, isAgentRole, labels, slots, type Catalog, type FieldIssue, type SchemeDraft, type Settings } from './view';
import { emptySlot, issuesFrom, resolved, trial } from './config';

const grid = { display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(min(210px,100%),1fr))', gap: 2 };
const names: Record<string, string> = {
  inherit: '继承', enabled: '开启', provider_default: '供应商默认', low: '低 · low', high: '高 · high', max: '最高 · max',
  disabled: '禁用', rewrite: '仅重写', original_rewrite: '原始 + 重写', multi: '多查询',
  original: '原始问题', relevance: '相关性', document: '原文顺序', rules: '规则', llm: 'LLM', hybrid: 'Hybrid',
  generation: '由 P04 判断可答性（不调用 P03）',
  strict_rag: 'Strict RAG', rag_first: 'RAG First', hybrid_knowledge: 'Hybrid Knowledge',
  report_only: '保留草稿', self_correction: '自动修正', reject: '拒绝输出',
};
export function WorkflowSettings({ scheme, catalog, onApply, onClose, issues = [] }: {
  scheme: SchemeDraft; catalog: Catalog; onApply: (settings: Settings) => void; onClose: () => void; issues?: FieldIssue[];
}) {
  const [draft, setDraft] = useState(scheme.settings);
  const agents = draft.mode === 'agents';
  const available = agents ? agentRoles : slots;
  const [node, setNode] = useState<PromptKey>(() => available.find(id =>
    issues[0]?.field.startsWith('nodes.' + id + '.')) ?? available[0]);
  const chat = draft.nodes[node] ?? emptySlot;
  const parent = catalog.inherits[node];
  const effective = resolved(draft, catalog, node);
  const prefix = 'nodes.' + node + '.';
  const { retrieval, rerank, context } = draft;
  const [checks, setChecks] = useState(issues);
  const pending = useRef<number | undefined>(undefined);
  useEffect(() => () => { window.clearTimeout(pending.current); pending.current = undefined; }, []);
  function change(patch: Partial<Settings>, checkNode = false) {
    const next = { ...draft, ...patch };
    setDraft(next);
    if ('chat_model_id' in patch || 'thinking' in patch || 'reasoning_effort' in patch || checkNode) {
      window.clearTimeout(pending.current);
      setChecks([]);
      const timer = window.setTimeout(async () => {
        try {
          const result = await workflows.validate(trial({ ...scheme, settings: next }));
          if (pending.current === timer) setChecks(result.errors);
        } catch (error) {
          const fields = issuesFrom((error as { detail?: unknown })?.detail);
          if (pending.current === timer) setChecks(fields.length ? fields : [{ field: '配置', code: '预检未完成，请在试运行前重新预检' }]);
        }
      }, 400);
      pending.current = timer;
    }
  }
  function updateChat(patch: Partial<ChatOptions>) {
    change({ nodes: { ...draft.nodes, [node]: { ...chat, ...patch } } }, Object.keys(patch).some(k => k !== 'prompt'));
  }
  function errors(field: string) {
    const issue = checks.find(item => item.field === field);
    return { error: !!issue, helperText: issue?.code, autoFocus: issues[0]?.field === field };
  }
  function select<T extends string>(field: string, label: string, current: T, options: readonly T[],
    update: (value: T) => void, disabled = false) {
    return <TextField select label={label} value={current} disabled={disabled} {...errors(field)}
      onChange={event => update(event.target.value as T)}>
      {!options.includes(current) && <MenuItem value={current} disabled>{current}（不可用）</MenuItem>}
      {options.map(key => <MenuItem key={key} value={key}>{(field === 'thinking' || field === 'reasoning_effort') && key === 'inherit'
        ? '兼容默认' : agents && field === 'rerank.query' && key === 'rewrite' ? '本次检索词' : names[key] ?? key}</MenuItem>)}
    </TextField>;
  }
  function choice(field: string, label: string, current: string | null, options: { id: string; name: string }[],
    update: (id: string | null) => void, fallback = '模型中心默认') {
    return <TextField select label={label} value={current ?? ''} {...errors(field)}
      slotProps={{ select: { displayEmpty: true }, inputLabel: { shrink: true } }}
      onChange={event => update(event.target.value || null)}>
      <MenuItem value="">{fallback}</MenuItem>
      {current && !options.some(item => item.id === current) && <MenuItem value={current} disabled>当前选项不可用</MenuItem>}
      {options.map(item => <MenuItem key={item.id} value={item.id}>{item.name}</MenuItem>)}
    </TextField>;
  }
  function number(field: string, label: string, value: number, update: (value: number) => void, max: number, min = 1) {
    return <TextField type="number" required label={label} {...errors(field)}
      slotProps={{ htmlInput: { min, max } }} value={Number.isNaN(value) ? '' : value}
      onChange={event => update(event.target.value ? Number(event.target.value) : NaN)} />;
  }
  function toggle(label: string, checked: boolean, update: (value: boolean) => void) {
    return <FormControlLabel label={label} control={<Switch checked={checked} onChange={(_, value) => update(value)} />} />;
  }
  const models = (purpose: string) => catalog.models.filter(m => m.purpose === purpose)
    .map(m => ({ id: m.id, name: m.display_name + ' · ' + m.provider + (m.default ? '（默认）' : '') }));
  const inheritedModel = resolved({ ...draft, nodes: { ...draft.nodes, [node]: emptySlot } }, catalog, node).model_id;
  const globalCaps = catalog.models.find(m => m.id === (draft.chat_model_id ?? catalog.default_chat_model_id))?.generation_capabilities;
  function reasoning(global: boolean) {
    const current = global ? draft : chat;
    const caps = global ? globalCaps : effective.capabilities;
    const update = (patch: ReasoningOptions) => global ? change(patch) : updateChat(patch);
    const enabled = (global ? draft : effective).thinking === 'enabled';
    const levels = enabled ? caps?.reasoning_efforts ?? [] : [];
    const effort = (global ? draft : effective).reasoning_effort;
    const specific = effort && effort !== 'inherit' && effort !== 'provider_default';
    const field = global ? '' : prefix;
    const title = global ? '全局 ' : agents ? '角色 ' : '节点 ';
    return <>
      {select(field + 'thinking', title + 'Thinking', current.thinking ?? 'inherit',
        ['inherit', 'enabled', 'disabled', 'provider_default'] as const, thinking => update({ thinking }))}
      {levels.length > 0 && select(field + 'reasoning_effort', title + 'Reasoning Effort', current.reasoning_effort ?? 'inherit',
        ['inherit', 'provider_default', ...levels] as const, reasoning_effort => update({ reasoning_effort }))}
      {specific && !levels.length && <Alert severity="warning" action={<Button onClick={() =>
        update({ reasoning_effort: global ? 'inherit' : 'provider_default' })}>清除强度</Button>}>
        {title}推理强度 {effort} 不适用</Alert>}
    </>;
  }
  const invalid = available.find(key => {
    const prompt = draft.nodes[key]?.prompt;
    if (prompt == null) return false;
    const rest = prompt.replace(/{{\s*([a-z_]+)\s*}}/g, (token, name) => catalog.variables[key]?.includes(name) ? '' : token);
    return !prompt.trim() || /{{|}}/.test(rest);
  });
  const problem = invalid ? catalog.prompt_ids[invalid] + ' 模板为空或含不允许的变量'
    : rerank.top_n > retrieval.candidate_limit ? 'TopN 不能超过候选上限'
    : draft.rewrite_mode === 'original_rewrite' && draft.max_queries < 2 ? '原始 + 重写至少需要两条查询'
    : draft.evaluation === 'rules' && draft.no_score === 'llm' ? '规则评估需要使用无分数规则' : '';
  return <Dialog open maxWidth="md" fullWidth onClose={onClose}>
    <DialogTitle>{agents ? 'Agent 设置' : '工作流设置'}</DialogTitle>
    <DialogContent dividers>
      <Stack component="form" id="workflow-settings" gap={2} onSubmit={event => {
        event.preventDefault();
        if (!problem) onApply(draft);
      }}>
        {checks.map((issue, i) => <Alert key={i} severity="warning">{issue.field} · {issue.code}</Alert>)}
        <Typography variant="h6">模型与业务 Prompt</Typography>
        <Box sx={grid}>
          {choice('chat_model_id', '全局 Chat', draft.chat_model_id, models('chat'), chat_model_id => change({ chat_model_id }))}
          {reasoning(true)}
          {choice('reranker_model_id', '全局 Reranker', draft.reranker_model_id, models('reranker'), reranker_model_id => change({ reranker_model_id }))}
        </Box>
        {agents ? <Typography variant="caption">三个角色分别继承全局模型和参数，使用结构化输出。只有主控可以委派任务。业务 Prompt 不能修改权限、可用工具或委派关系。</Typography>
          : <Typography variant="caption">P01–P08 默认关闭 Thinking。P06 继承 P04，P08 继承 P07。选择兼容默认时，P07、P08 沿用供应商默认，可能开启推理。</Typography>}
        <Box sx={grid}>
          <TextField select label={agents ? '配置角色' : '配置节点'} value={node} onChange={event => setNode(event.target.value as PromptKey)}>
            {available.map(id => <MenuItem value={id} key={id}>{catalog.prompt_ids[id]} · {
              isAgentRole(id) ? agentLabels[id] : id === 'correction' ? '答案修正' : labels[id].replace(/^\d+ /, '')}</MenuItem>)}
          </TextField>
          {choice(prefix + 'model_id', agents ? '角色 Chat' : '节点 Chat', chat.model_id, models('chat'), model_id => updateChat({ model_id }),
            '继承 · ' + (catalog.models.find(m => m.id === inheritedModel)?.display_name ?? '默认'))}
          {reasoning(false)}
          {(['temperature', 'max_tokens'] as const).map(key => <TextField key={node + key} type="number"
            label={key === 'temperature' ? 'Temperature' : '最大输出 Token'} {...errors(prefix + key)}
            placeholder={key === 'temperature' && effective.omitTemp ? '不发送' : '继承 · ' + (effective[key] ?? '默认')} value={chat[key] ?? ''}
            slotProps={{ inputLabel: { shrink: true }, htmlInput: key === 'temperature'
              ? { min: 0, max: 2, step: 'any' } : { min: 1, max: 384000 } }}
            onChange={event => updateChat({ [key]: event.target.value ? Number(event.target.value) : null })} />)}
          {['generation', 'correction', 'direct', 'system'].includes(node) &&
            choice(prefix + 'streaming', '节点流式输出', chat.streaming == null ? null : String(chat.streaming),
              [{ id: 'true', name: '开启' }, { id: 'false', name: '关闭' }],
              v => updateChat({ streaming: v === null ? null : v === 'true' }), '继承 · ' + (effective.streaming ? '开' : '关'))}
        </Box>
        {isAgentRole(node) && <Typography variant="body2" color="text.secondary">{agentDuties[node]}</Typography>}
        <Typography variant="body2">{catalog.prompt_ids[node]} · {effective.model?.display_name ?? '默认模型'} · Thinking {names[effective.thinking]}
          {effective.thinking === 'enabled' && !!effective.capabilities?.reasoning_efforts.length &&
            ' · 推理强度 ' + names[effective.reasoning_effort]}
          {effective.omitTemp && effective.temperature == null && ' · 不发送 Temperature'}</Typography>
        {((effective.thinking === 'enabled' && !effective.capabilities?.can_enable)
          || (effective.thinking === 'disabled' && !effective.capabilities?.can_disable)) &&
          <Alert severity="warning">当前模型未验证所选 Thinking 能力，请调整模型或选择供应商默认。</Alert>}
        {effective.omitTemp && effective.temperature != null &&
          <Alert severity="warning">当前模式与 Temperature 冲突，请清空本节点或上级的显式设置。</Alert>}
        <Typography variant="caption">留空的参数逐项继承{parent ? catalog.prompt_ids[parent] : '全局或模型默认值'}，业务 Prompt 独立。</Typography>
        <TextField multiline minRows={3} maxRows={10} label="业务 Prompt" value={effective.prompt ?? ''}
          {...errors(prefix + 'prompt')} slotProps={{ htmlInput: { maxLength: 16000 } }}
          helperText={errors(prefix + 'prompt').helperText ?? '全局共享，请勿填写私有资料。可用变量 ' + (catalog.variables[node] ?? []).map(v => '{{' + v + '}}').join(' ')}
          onChange={event => updateChat({ prompt: event.target.value })} />
        <Stack direction="row">
          <Button onClick={() => updateChat({ prompt: null })}>恢复默认 Prompt</Button>
          <Button onClick={() => updateChat(emptySlot)}>{agents ? '恢复本角色默认值' : '恢复本节点默认值'}</Button>
        </Stack>
        <Divider />
        <Typography variant="h6">{agents ? 'Research 检索与重排' : '问题重写与检索'}</Typography>
        <Box sx={grid}>
          {!agents && <>
            {select('rewrite_mode', '重写模式', draft.rewrite_mode, ['disabled', 'rewrite', 'original_rewrite', 'multi'] as const, rewrite_mode => change({ rewrite_mode }))}
            {number('max_queries', '最多查询数', draft.max_queries, max_queries => change({ max_queries }), 3)}
          </>}
          {select('retrieval.mode', '检索模式', retrieval.mode, catalog.modes, mode => change({ retrieval: { ...retrieval, mode } }))}
          {choice('retrieval.profile_key', 'Embedding 空间', retrieval.profile_key,
            catalog.profiles.map(p => ({ id: p.profile_key, name: [p.model, p.dimension, p.metric, p.target_space].join(' · ') })),
            profile_key => change({ retrieval: { ...retrieval, profile_key } }), '兼容索引')}
          {number('retrieval.top_k', '每条查询 TopK', retrieval.top_k, top_k => change({ retrieval: { ...retrieval, top_k } }), 100)}
          {!agents && <>
            {select('retrieval.fusion', '跨查询融合', retrieval.fusion, ['union', 'rrf'] as const, fusion => change({ retrieval: { ...retrieval, fusion } }))}
            {number('retrieval.rrf_k', '跨查询 RRF k', retrieval.rrf_k, rrf_k => change({ retrieval: { ...retrieval, rrf_k } }), 1000)}
          </>}
          {number('retrieval.hybrid_rrf_k', 'Hybrid RRF k', retrieval.hybrid_rrf_k, hybrid_rrf_k => change({ retrieval: { ...retrieval, hybrid_rrf_k } }), 1000)}
          {number('retrieval.candidate_limit', '候选上限', retrieval.candidate_limit, candidate_limit => change({ retrieval: { ...retrieval, candidate_limit } }), 50)}
          {toggle('启用重排', rerank.enabled, enabled => change({ rerank: { ...rerank, enabled } }))}
          {choice('rerank.model_id', '节点 Reranker', rerank.model_id, models('reranker'), model_id => change({ rerank: { ...rerank, model_id } }), '继承全局')}
          {number('rerank.top_n', '截取 TopN', rerank.top_n, top_n => change({ rerank: { ...rerank, top_n } }), 50)}
          {select('rerank.query', '重排依据', rerank.query, ['original', 'rewrite'] as const, query => change({ rerank: { ...rerank, query } }))}
          {!agents && <TextField label="重排阈值（可选）" type="number" value={rerank.threshold ?? ''} {...errors('rerank.threshold')}
            slotProps={{ htmlInput: { step: 'any' } }} onChange={e => change({ rerank: { ...rerank, threshold: e.target.value ? Number(e.target.value) : null } })} />}
          {toggle('允许重排降级', rerank.allow_degraded, allow_degraded => change({ rerank: { ...rerank, allow_degraded } }))}
        </Box>
        <Typography variant="h6">{agents ? '证据上下文' : '上下文与检索评估'}</Typography>
        <Box sx={grid}>
          {toggle('扩展邻块', context.neighbors, neighbors => change({ context: { ...context, neighbors } }))}
          {number('context.before', '向前扩展', context.before, before => change({ context: { ...context, before } }), 3, 0)}
          {number('context.after', '向后扩展', context.after, after => change({ context: { ...context, after } }), 3, 0)}
          {number('context.budget', '证据预算（UTF-8 字节）', context.budget, budget => change({ context: { ...context, budget } }), 384000)}
          {select('context.order', '证据排序', context.order, ['relevance', 'document'] as const, order => change({ context: { ...context, order } }))}
          {!agents && select('evaluation', '检索评估', draft.evaluation, ['rules', 'llm', 'hybrid', 'generation'] as const,
            evaluation => change({ evaluation, no_score: evaluation === 'rules' ? 'rules' : draft.no_score }))}
          {!agents && select('no_score', '无分数策略', draft.no_score, ['rules', 'llm'] as const, no_score => change({ no_score }), ['rules', 'generation'].includes(draft.evaluation))}
        </Box>
        {!agents && <>
        <Typography variant="h6">答案生成与校验</Typography>
        <Box sx={grid}>
          {select('strategy', '回答策略', draft.strategy, ['strict_rag', 'rag_first', 'hybrid_knowledge'] as const, strategy => change({ strategy }))}
          {toggle('流式草稿', draft.streaming, streaming => change({ streaming }))}
          {toggle('允许无证据回退', draft.allow_fallback, allow_fallback => change({ allow_fallback }))}
          {toggle('语义校验', draft.semantic_verification, semantic_verification => change({ semantic_verification }))}
          {select('failure_policy', '校验失败策略', draft.failure_policy, ['report_only', 'self_correction', 'reject'] as const, failure_policy => change({ failure_policy }))}
          {number('max_corrections', '最多修正次数', draft.max_corrections, max_corrections => change({ max_corrections }), 3, 0)}
        </Box>
        <Typography color="text.secondary">基础检查始终执行。</Typography>
        </>}
      </Stack>
    </DialogContent>
    <DialogActions>{problem && <Typography color="error">{problem}</Typography>}<Button onClick={onClose}>取消</Button>
      <Button form="workflow-settings" type="submit" variant="contained" disabled={!!problem}>应用设置</Button>
    </DialogActions>
  </Dialog>;
}

import type { ReactNode } from 'react';
import type { NodeDetail } from '../../api/workflows';
import {
  Alert, Box, Button, LinearProgress, Stack, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography,
} from '@mui/material';
import { AnswerMarkdown } from './AnswerMarkdown';
import { scopeLabel } from './SourcePicker';
import { elapsed, type Evidence, type Round, type RunView } from './view';

type Data = Record<string, unknown>;
const obj = (x: unknown): Data => x && typeof x === 'object' && !Array.isArray(x) ? x as Data : {};
const list = (x: unknown): unknown[] => Array.isArray(x) ? x : [];
const number = (x: unknown) => typeof x === 'number' ? x : undefined;
const score = (x: unknown) => number(x)?.toFixed(5) ?? '—';
const words: Record<string, string> = {
  title: '标题', ai_title: 'AI 标题', filename: '文件名', description: '描述', keywords: '关键词',
  exact: '明确指定', manual: '手动选择', selected: '手动选择',
  passed: '通过', failed: '失败', not_run: '未执行', not_applicable: '不适用', partial: '部分充分',
  sufficient: '充分', insufficient: '证据不足', generation: '生成回答', direct: '直接回答',
  answer: '有据回答', assess_in_generation: '授权范围检查通过，交由 P04 判断',
  correct: '自动修正', accept: '接受', reject: '拒绝交付', report: '仅报告问题',
  rag_qa: '知识问答', rules: '规则', hybrid: '混合', semantic: '语义评估', original: '原始', rewrite: '重写',
};
function value(x: unknown): string {
  if (Array.isArray(x)) return x.map(value).join('、') || '无';
  if (typeof x === 'boolean') return x ? '是' : '否';
  if (typeof x === 'number') return String(x);
  if (typeof x === 'string' && x) return Object.hasOwn(words, x) ? words[x] : x;
  return '未提供';
}
export function Facts({ data }: { data: Data }) {
  return <Box component="dl" sx={{ display: 'grid', gridTemplateColumns: 'max-content 1fr', gap: 1, m: 0 }}>
    {Object.entries(data).filter(([, x]) => x != null).map(([key, x]) =>
      <Box component="div" key={key} sx={{ display: 'contents' }}>
        <Typography component="dt" color="text.secondary">{key}</Typography>
        <Typography component="dd" sx={{ minWidth: 0, m: 0 }}>{value(x)}</Typography>
      </Box>)}
  </Box>;
}
function Rows({ headings, rows }: { headings: string[]; rows: ReactNode[][] }) {
  if (!rows.length) return null;
  return <TableContainer sx={{ maxHeight: '43vh', border: 1, borderColor: 'divider', borderRadius: 1 }}>
    <Table stickyHeader size="small" sx={{ '& td, & th': { p: 1.15, whiteSpace: 'nowrap' } }}>
      <TableHead><TableRow>{headings.map(h => <TableCell key={h}>{h}</TableCell>)}</TableRow></TableHead>
      <TableBody>{rows.map((row, i) => <TableRow key={i} hover>{row.map((cell, j) =>
        <TableCell key={j}>{cell ?? '—'}</TableCell>)}</TableRow>)}</TableBody>
    </Table>
  </TableContainer>;
}
export function ModelCalls({ item }: { item: NodeDetail }) {
  return <Rows headings={['实际模型', '状态', '耗时', 'TTFT', '输入 Token', '缓存 Token', '输出 Token', '推理 Token', '计量']}
      rows={item.calls.map(c => [c.model_name, c.success ? '成功' : c.error_code ?? '失败',
        c.latency_ms == null ? null : elapsed(c.latency_ms), c.ttft_ms == null ? null : elapsed(c.ttft_ms),
        c.input_tokens, c.cached_input_tokens, c.output_tokens, c.reasoning_tokens,
        c.estimated ? '估算' : c.total_tokens == null ? '未提供' : '已记录'])} />;
}
export function DocumentMatches({ documents, run }: { documents: unknown; run?: RunView }) {
  const matches = list(documents).map(obj);
  if (!matches.length) return null;
  return <Rows headings={['候选文档', '匹配字段', ...(run ? ['正文召回', '进入候选池', '最终引用'] : ['标识'])]}
    rows={matches.map(m => {
      const refs = run?.evidence.filter(e => e.documentId === m.document_id && e.citation && run.finalRefs?.includes(e.citation));
      const name = String(m.filename || m.name || '');
      return [
        <Box sx={{ whiteSpace: 'normal', overflowWrap: 'anywhere', minWidth: 170, maxWidth: 300 }}>
          {String(m.title || name)}
          {!!m.title && m.title !== name && <Typography variant="caption" display="block">{name}</Typography>}
        </Box>, value(m.fields),
        ...(run ? [value(m.hit), value(m.selected), !run.finalRefs ? '—' : refs?.length ?
          refs.map(e => '[' + e.citation + ']').join('') : run.unavailableRefs?.length ? '无法核对' : '未引用'] : [value(m.id)]),
      ];
    })} />;
}
export function pages(e: Evidence, chunkId?: unknown) {
  const all = [...new Set(e.chunks?.filter(c => chunkId == null || c.id === chunkId).flatMap(c => c.pages ?? []))].sort((a, b) => a - b);
  return all.length ? '页 ' + all.join('、') : '页码未提供';
}
interface Props { run: RunView; step: Round; onEvidence: (id: string) => void }

export function NodeBusiness({ run, step, onEvidence }: Props) {
  const item = step.detail;
  if (!item) return null;
  const key = item.node_key;
  const round = item.round_no;
  const out = obj(item.outputs);
  const route = obj(run.steps.route?.[0].detail?.outputs);
  const candidates = list(out.candidates).map(obj);
  const matched = (id: unknown) => run.evidence.find(e => e.chunks?.some(c => c.id === id && c.hit))
    ?? run.evidence.find(e => e.chunks?.some(c => c.id === id));
  function source(id: unknown) {
    const evidence = matched(id);
    return evidence ? <Button onClick={() => onEvidence(evidence.id)} title={[evidence.document, ...evidence.kbIds ?? []].join(' · ')}>
      [{evidence.citation}] {evidence.document.slice(0, 11)}… · {pages(evidence, id)}
    </Button> : <span title={String(id)}>未提供 · {String(id ?? '').slice(0, 8)}</span>;
  }
  function refs(ids: unknown, expanded = false) {
    return <Stack direction={expanded ? 'column' : 'row'} flexWrap="wrap" gap={0.5}>
      {list(ids).map(id => {
        const e = run.evidence.find(entry => entry.citation === id);
        return e ? <Button key={e.id} onClick={() => onEvidence(e.id)}
          sx={{ justifyContent: 'start', textAlign: 'left', minWidth: 0, overflowWrap: 'anywhere' }}>
          [{e.citation}] {expanded && [e.document, pages(e), e.truncated ? '已截断' : ''].filter(Boolean).join(' · ')}
        </Button> : <Typography key={String(id)}>[{value(id)}] 原文不可用</Typography>;
      })}
    </Stack>;
  }
  function content() {
    switch (key) {
      case 'intent':
      case 'route':
        return <Facts data={{ 原始问题: run.question, 意图: out.intent, 动作: out.action, 来源限制: out.source,
          关键词: out.keywords, 指定知识库: out.kb_names, 指定文档: out.document_names,
          路由: route.path, 判定依据: route.reason, 限定来源: route.source_limited,
          知识库数量: route.kb_count, 文档数量: route.document_count }} />;
      case 'rewrite':
        return <>
          <Facts data={{ 原始问题: out.original ?? run.question, 重复项: out.duplicates, 截断数量: out.truncated,
            回退原因: out.fallback_reason }} />
          <Rows headings={['ID', '类型', '实际执行 Query']} rows={list(out.queries).map(obj).map(q =>
            [value(q.id), value(q.kind), <Box sx={{ whiteSpace: 'pre-wrap', minWidth: 230 }}>{typeof q.text === 'string' ? q.text : '未提供'}</Box>])} />
          {out.output_diagnostic != null && <Alert severity="warning">
            <Typography fontWeight={700}>输出诊断 · output_diagnostic</Typography>
            <Facts data={obj(out.output_diagnostic)} />
          </Alert>}
        </>;
      case 'retrieval': {
        const lanes = list(out.lanes).map(obj);
        const missing = out.comparison && run.status === 'completed' && !run.unavailableRefs?.length
          ? list(out.matches).map(obj).filter(m => !run.evidence.some(e =>
            e.documentId === m.document_id && e.citation && run.finalRefs?.includes(e.citation))) : [];
        return <>
          {Array.isArray(out.matches) && <>
            <Facts data={{ 资料范围: scopeLabel(run.snapshot?.source_scope) ?? '自动选择',
              可检索文档数: route.path === 'rag' ? route.document_count : undefined,
              文档匹配: out.matches.length ? undefined : '无匹配，沿用正文检索' }} />
            <DocumentMatches documents={out.matches} run={run} />
            {!!missing.length && <Alert severity="warning">比较缺口 · 以下目标缺少最终引用
              {missing.map(m => String(m.filename || m.title)).join('、')}</Alert>}
            {!!run.finalRefs?.length && <><Typography fontWeight={700}>最终引用</Typography>{refs(run.finalRefs, true)}</>}
          </>}
          <Typography fontWeight={700}>检索通道 · {new Set(lanes.map(l => l.query)).size} 条查询 · {candidates.length} 个融合候选</Typography>
          <Rows headings={['Query', '模式', '召回', '空间', '降级']} rows={lanes.map(l =>
            [value(l.query), value(l.mode), number(l.count), value(l.space), l.degraded == null ? '—' : value(l.degraded)])} />
          <Typography fontWeight={700}>单路排名与跨 Query 融合</Typography>
          <Rows headings={['原融合排名', '调整后排名', 'Query', 'Dense', 'Lexical', '通道排名', 'Query 排名', '融合分数', '来源与页码', 'Chunk ID']}
            rows={candidates.flatMap(c => list(c.queries).map(obj).flatMap(q => list(q.ranks).map(obj).map(r =>
              [number(c.original_rank ?? c.rank), c.original_rank == null ? null : number(c.rank),
                value(q.query), number(r.dense_rank), number(r.lexical_rank), number(r.rank), number(q.rank),
                score(c.score), source(c.chunk_id), value(c.chunk_id)])))} />
        </>;
      }
      case 'rerank':
        return <>
          <Facts data={{ 执行重排: out.applied, TopN: out.top_n, 查询回退: out.query_fallback }} />
          <Rows headings={['重排前', '重排后', '名次变化', 'Rerank Score', 'TopN', '来源与页码', 'Chunk ID']}
            rows={candidates.map(c => {
              const before = number(c.before), after = number(c.after), limit = number(out.top_n);
              const diff = before != null && after != null ? before - after : null;
              return [before, after, diff == null ? '—' : diff > 0 ? '↑ ' + diff : diff < 0 ? '↓ ' + -diff : '持平',
                score(c.score), after != null && limit != null ? value(after <= limit) : '—', source(c.chunk_id), value(c.chunk_id)];
            })} />
        </>;
      case 'context': {
        const budget = number(out.budget), tokens = number(out.tokens);
        return <>
          <Stack gap={1}>
            <Typography fontWeight={700}>上下文预算 · {value(tokens)} / {value(budget)} Token</Typography>
            {budget != null && budget > 0 && tokens != null && <LinearProgress variant="determinate"
              aria-label="预算占用" value={Math.min(100, 100 * tokens / budget)} sx={{ height: 7, borderRadius: 1 }} />}
            <Typography variant="body2" color="text.secondary">
              {value(out.counter)} · {out.counter_mode === 'estimate' ? '估算值' : value(out.counter_mode)} · 模型实际用量另计
            </Typography>
          </Stack>
          <Rows headings={['对象', '总数', '完整保留', '部分保留', '省略', '正文成本']} rows={[
            ['命中块', number(out.hits), number(out.hits_full), number(out.hits_partial), number(out.hits_omitted), number(out.core_body_cost)],
            ['相邻块', number(out.expanded), undefined, number(out.neighbors_partial), number(out.neighbors_omitted), number(out.neighbor_body_cost)],
          ]} />
          <Typography>选中邻块 {value(out.neighbors_selected)} · 渲染开销 {value(out.rendering_overhead)} · 合并段落 {value(out.passages)}</Typography>
          {refs(out.refs, true)}
          {Array.isArray(out.omitted) && <details><summary>省略记录（{out.omitted.length}）</summary>
            <Rows headings={['类型', '原因', '偏移', 'Chunk ID']} rows={out.omitted.map(obj).map(o =>
              [o.hit ? '命中' : '邻块', value(o.reason), number(o.offset), value(o.chunk_id)])} /></details>}
        </>;
      }
      case 'evaluation':
        return <>
          <Facts data={{ 评估模式: step.evaluationMode === 'generation' ? '生成时判断' : step.evaluationMode, 证据覆盖: out.coverage, 分数状态: out.score_state,
            判定依据: out.reason, 分支决策: out.decision, 证据缺口: out.missing, 冲突: out.conflicts }} />
          {out.reason === 'assess_in_generation' ? <>
            <Typography fontWeight={700}>未调用 P03 · 本轮可引用范围</Typography>{refs(out.context_refs, true)}
          </> : <><Typography fontWeight={700}>支持证据{list(out.supporting_refs).length === 0 && ' · 无记录'}</Typography>{refs(out.supporting_refs, true)}</>}
          {['insufficient', 'direct'].includes(String(out.decision)) && <Alert severity="info">未生成 RAG 草稿</Alert>}
        </>;
      case 'generation':
        return <>
          <Typography fontWeight={700}>{round > 1 ? '修正草稿' : '生成草稿'} · 第 {round} 轮</Typography>
          {round === 1 && run.steps.evaluation?.[0]?.detail && <Facts data={{
            独立评估: run.steps.evaluation[0].detail.calls.length ? '已调用 P03' : '未调用 P03',
            评估缺口: obj(run.steps.evaluation[0].detail.outputs).missing,
            评估冲突: obj(run.steps.evaluation[0].detail.outputs).conflicts,
          }} />}
          <Facts data={{ 模板: out.prompt, 回答状态: out.answer_status, 输入证据编号: out.refs }} />
          {typeof out.draft === 'string' && <AnswerMarkdown text={out.draft} evidence={run.evidence} onEvidence={onEvidence} />}
          {refs(out.refs)}
        </>;
      case 'verification': {
        const verdict = out.verification ? obj(out.verification) : out;
        const next = run.steps.generation?.some(r => r.number === round + 1);
        return <>
          <Facts data={{ 基础校验: verdict.basic, 语义校验: verdict.semantic, 决策: verdict.next_step, 输入证据编号: out.refs,
            触发下一轮: next, 最终交付: run.answer && run.source === 'RAG' && !next && verdict.next_step === 'accept' ? '已交付' : '未交付' }} />
          {list(verdict.issues).map(obj).map((issue, i) => <Alert key={i} severity="warning">
            <strong>{value(issue.code)}</strong> · {value(issue.detail)}{refs(issue.refs)}
          </Alert>)}
        </>;
      }
      default: return null;
    }
  }
  return <>
    <ModelCalls item={item} />
    {(item.outputs != null || key === 'intent' || key === 'rewrite') && content()}
  </>;
}

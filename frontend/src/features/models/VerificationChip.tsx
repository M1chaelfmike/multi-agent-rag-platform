import { Chip, CircularProgress, Tooltip } from '@mui/material';
import type { ModelVerification } from '../../api/types';
import { formatDate } from '../../components/ui';

const states: Record<string, string> = {
  verified: '验证通过', failed: '验证失败', unavailable: '验证失败', stale: '验证已失效',
  verifying: '正在验证', uncertain: '验证中断',
};

const errors: Record<string, string> = {
  CHAT_OUTPUT_TRUNCATED: '模型输出因 Token 上限被截断',
  CHAT_OUTPUT_EMPTY: '模型返回空回复',
  CHAT_PROBE_ANSWER_MISMATCH: '模型回复未遵循验证指令',
  VISION_PROBE_COLOR_MISMATCH: '图片理解结果与测试图片颜色不符',
  VISION_RESPONSE_INVALID: '多模态响应结构无效',
  MODEL_VISION_UNSUPPORTED: '该模型不支持图片输入',
  P5_EMBEDDING_VECTOR_ZERO: '返回的向量全为零',
  RERANK_PROBE_ORDER_INVALID: '重排相关性排序未通过验证',
  MODEL_TOOL_PROBE_FAILED: '第 1 轮响应缺少有效的工具调用',
  MODEL_TOOL_ROUNDTRIP_FAILED: '第 2 轮工具结果回传验证失败',
  PROVIDER_TOOL_ARGUMENTS_INVALID: '工具调用参数不符合验证契约',
  MODEL_REASONING_PROBE_FAILED: '响应缺少可观测的推理协议证据',
  MODEL_REASONING_ANSWER_MISMATCH: '推理结果答案不正确',
  MODEL_JSON_PROBE_FAILED: 'JSON 对象缺少预期的值',
  CHAT_JSON_OUTPUT_INVALID: '响应不是有效的 JSON 对象',
  MODEL_STREAMING_PROBE_FAILED: '流式响应缺少预期的内容',
  MODEL_STREAMING_SINGLE_CHUNK_INSUFFICIENT: '仅收到单块响应，无法确认原生增量流式输出',
  CHAT_STREAM_CONTENT_TYPE_INVALID: '响应不是有效的 SSE 流式协议',
  CHAT_STREAM_PROVIDER_ERROR: '流式传输中收到服务商错误事件',
  CHAT_STREAM_INCOMPLETE: '流式响应未完整结束',
  PROVIDER_TIMEOUT: '模型请求超时',
  VERIFY_ATTEMPT_EXPIRED: '验证请求已过期',
  VERIFY_MODEL_CHANGED: '验证期间模型配置发生变更',
};

export function VerificationChip({ label, verification, context, restriction, availability, busy, onVerify, presentation, detail }: {
  label: string; verification: ModelVerification; context?: string; restriction?: string; availability?: string; busy?: boolean;
  onVerify: () => void;
  presentation?: { label: string; color: 'default' | 'success' | 'warning' | 'error' }; detail?: string;
}) {
  const status = busy ? '正在验证' : presentation?.label ?? states[verification.status] ?? '待验证';
  const color = presentation?.color ?? (verification.status === 'verified' ? 'success'
    : ['failed', 'unavailable'].includes(verification.status) ? 'error' : 'warning');
  const action = color === 'success' ? '点击再次验证' : color === 'error' || verification.requires_reverification
    ? '点击重新验证' : '点击验证';
  const hint = busy ? '正在执行验证' : restriction ?? action;
  const name = context ? `${label}（${context}）` : label;
  return <Tooltip describeChild arrow slotProps={{ tooltip: { sx: { fontSize: '0.75rem', lineHeight: 1.5 } } }} title={<>
    <div>{name} · {status}</div>
    {verification.checked_at && <div>最近验证 {formatDate(verification.checked_at)}</div>}
    {verification.method && <div>验证方式 {verification.method}</div>}
    {verification.probe_version && <div>探针版本 {verification.probe_version}</div>}
    {detail && <div>{detail}</div>}
    {verification.error && <div>错误码 {verification.error}</div>}
    {verification.error && errors[verification.error] && <div>{errors[verification.error]}</div>}
    {verification.requires_reverification && <div>需要重新验证</div>}
    {availability && availability !== restriction && <div>{availability}</div>}
    <div>{hint}</div>
  </>}>
    <Chip component="button" type="button" clickable tabIndex={0}
      aria-label={`${name}，${status}，${hint}`} aria-busy={busy || undefined} aria-disabled={Boolean(busy || restriction)}
      onClick={() => { if (!busy && !restriction) onVerify(); }}
      icon={busy ? <CircularProgress size={12} color="inherit" /> : undefined}
      size="small" variant="outlined" color={color} label={label}
      sx={{ '&[aria-disabled="true"]': { cursor: 'default' }, '&:focus-visible': { outline: '2px solid currentColor', outlineOffset: 2 } }} />
  </Tooltip>;
}

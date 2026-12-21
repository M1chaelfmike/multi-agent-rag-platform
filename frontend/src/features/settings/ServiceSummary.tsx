import { useState, type ReactNode } from 'react';
import { Box, ButtonBase, Chip, Collapse, Paper, Stack, Tooltip, Typography } from '@mui/material';
import bailian from '../../assets/providers/bailian.svg';
import deepseek from '../../assets/providers/deepseek.svg';
import llamaSwap from '../../assets/providers/llama-swap.png';
import siliconCloud from '../../assets/providers/siliconcloud.svg';
import { Icon } from '../../components/ui';
import { fieldGrid, useFresh, type Check } from './ConfigurationFeedback';

const providerLogos = new Map([
  ['local', llamaSwap],
  ['cloud', siliconCloud],
  ['deepseek', deepseek],
  ['dashscope', bailian],
]);

const services = {
  provider: ['服务商', '模型服务', 'model', '测试模型列表读取权限。注册数量来自模型管理，模型能力需单独验证。'],
  database: ['PostgreSQL', '关系数据库', 'library', '检查当前数据库连接及权限。'],
  minio: ['MinIO', '对象存储', 'source', '检查存储桶，未验证写入权限。'],
  milvus: ['Milvus', '向量数据库', 'index', '检查业务数据库。Token 状态不能证明服务端认证或权限隔离。'],
  mineru: ['MinerU', '文档解析', 'document', '健康检查不验证文档解析。VLM 地址填写 MinerU 可访问的推理根地址，不含 /v1，与图片增强 Provider 独立。'],
} as const;

export function configState(saved?: { revision: number; schema_version: number; settings?: Record<string, unknown> }) {
  if (!saved) return '未知';
  if (!saved.revision) return '未配置';
  if (saved.schema_version !== 2 || typeof saved.settings?.enabled !== 'boolean') return '已配置';
  return saved.settings.enabled ? '已启用' : '已停用';
}

export function ServiceSummary({ name, state, check, revision, running, children, editing, providerId, providerTitle, providerDescription }: {
  providerId?: string; providerTitle?: string; providerDescription?: string;
  name: keyof typeof services; state: string; check?: Check; revision?: Check['revision'];
  running?: boolean; children: ReactNode; editing?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [label, purpose, icon, hint] = services[name];
  const logo = name === 'provider' && providerId ? providerLogos.get(providerId) : undefined;
  const title = providerTitle ?? label;
  const fresh = useFresh(check) && check?.revision === revision;
  const result = running ? '测试中…' : !check ? '尚未测试' : !fresh ? '测试已过期'
    : check.missing?.length ? '资源缺失' : check.failed ? '最近测试失败' : '最近测试成功';
  return <Paper component="section" variant="outlined" sx={{ borderRadius: '12px', overflow: 'hidden', overflowWrap: 'anywhere' }}>
    <ButtonBase aria-label={(open ? '收起' : '展开') + title} aria-expanded={open} onClick={() => setOpen(!open)}
      sx={{ width: '100%', gap: 1.5, p: 2, textAlign: 'left', '&:hover, &:focus-visible': { bgcolor: 'action.hover' } }}>
      <Box sx={{ display: 'grid', placeItems: 'center', color: 'primary.main', bgcolor: 'action.hover', borderRadius: '10px', width: 40, height: 40, flexShrink: 0 }}>
        {logo ? <img src={logo} alt="" width={28} height={28} /> : <Icon name={icon} size={23} />}
      </Box>
      <Stack direction="row" flexWrap="wrap" gap={1} alignItems="center" flex={1}>
        <Stack flex="1 1 140px"><Typography variant="subtitle1" fontWeight={650}>{title}</Typography>
          <Typography variant="body2" color="text.secondary">{providerDescription ?? purpose}</Typography></Stack>
        {editing && <Chip size="small" label="编辑中" color="warning" />}
        <Chip size="small" label={state} color={state === '已启用' || state === '已连接' ? 'primary' : 'default'} />
        <Chip size="small" variant="outlined" label={result} color={!fresh || running ? 'default' : check?.missing?.length ? 'warning' : check?.failed ? 'error' : 'success'} />
      </Stack>
      <Box sx={{ display: 'flex', transform: open ? 'rotate(90deg)' : undefined }}><Icon name="chevron" /></Box>
    </ButtonBase>
    <Collapse in={open}>
      <Stack sx={{ borderTop: 1, borderColor: 'divider', p: 2 }} gap={1.5}>
        <Tooltip title={hint}><Typography tabIndex={0} variant="caption" color="text.secondary" sx={{ width: 'fit-content', display: 'flex', gap: 0.5 }}>
          <Icon name="info" size={16} />测试范围
        </Typography></Tooltip>
        {children}
      </Stack>
    </Collapse>
  </Paper>;
}

export function InfoGrid({ values }: { values: Record<string, ReactNode> }) {
  return <Box component="dl" sx={{ ...fieldGrid, m: 0 }}>
    {Object.entries(values).map(([key, value]) => <Box key={key}>
      <Typography component="dt" variant="caption" color="text.secondary">{key}</Typography>
      <Typography component="dd" variant="body2" sx={{ m: 0 }}>{value ?? '—'}</Typography>
    </Box>)}
  </Box>;
}

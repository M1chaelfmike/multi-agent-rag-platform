import { Box, Stack, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import type { TaskArtifact, TaskRunSummary } from '../../api/taskCenter';
import { formatResourceTime } from '../../components/ResourceList';
import { StatusChip } from './StageTable';

function name(value: unknown) {
  return typeof value === 'string' && !/[{}=]|[a-f0-9]{8}-[a-f0-9-]{27}|[a-f0-9]{32}/i.test(value)
    ? value : undefined;
}

function records(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value) ? value.filter(v => v && typeof v === 'object') : [];
}

export function TaskProducts({ run, items }: { run: TaskRunSummary; items: TaskArtifact[] }) {
  if (!items.length) return <Typography color="text.secondary">暂无处理产物</Typography>;
  const detail = (stage: string) => run.stages.find(s => s.stage === stage)?.detail ?? {};
  const builds = new Map<unknown, string>();
  for (const [strategy, id] of Object.entries(detail('CHUNK').builds ?? {})) {
    if (typeof id === 'string') builds.set(id, name(strategy) ?? '—');
  }
  for (const build of run.refresh?.builds ?? []) {
    if (build.build_id) builds.set(build.build_id, name(build.label) ?? name(build.strategy_id) ?? '—');
  }
  const emb = detail('EMBEDDING');
  const pairs = new Map([...records(emb.pairs), ...records(emb.embeddings)]
    .map(pair => [pair.embedding_id, pair.build_id]));
  const resources = new Map(records(detail('MILVUS').resources).map(r => [r.object_id, r]));
  const models = new Map<unknown, string>();
  items.filter(a => a.artifact_type === 'embedding').forEach(a => {
    models.set(a.artifact_id, name(a.metadata.model) ?? '—');
  });
  const sections: [TaskArtifact['artifact_type'], string, string[]][] = [
    ['markdown', '文档解析', ['解析方式', '阶段结束时间', '状态']],
    ['chunk_build', '文档切分', ['切分策略', '分块数量', '状态']],
    ['embedding', '向量化', ['向量模型', '切分策略', '状态']],
    ['milvus_resource', '向量索引', ['对应策略', '向量模型', '入库状态']],
    ['index_version', '索引发布', ['索引版本', '阶段结束时间', '发布状态']],
  ];
  return <Stack gap={2.5}>
    {sections.map(([type, title, columns]) => {
      const group = items.filter(a => a.artifact_type === type);
      if (!group.length) return null;
      return <Box key={type}>
        <Typography mb={1} fontWeight={650}>{title}</Typography>
        <Table size="small" aria-label={title} sx={{ tableLayout: 'fixed', '& th': { bgcolor: 'action.hover' },
          '& th, & td': { p: 1, fontSize: 13, overflowWrap: 'anywhere' } }}>
          <TableHead><TableRow>{columns.map(c => <TableCell key={c}>{c}</TableCell>)}</TableRow></TableHead>
          <TableBody>{group.map((item, i) => {
            const { artifact_id: id, metadata: meta } = item;
            const resource = resources.get(id);
            const time = formatResourceTime(item.created_at ?? '');
            const kind = meta.kind === 'mineru' ? 'MinerU' : name(meta.kind);
            const cells = {
              markdown: [kind, time],
              chunk_build: [builds.get(id), typeof meta.chunk_count === 'number' ? meta.chunk_count : undefined],
              embedding: [models.get(id), builds.get(pairs.get(id))],
              milvus_resource: [builds.get(resource?.build_id), models.get(resource?.embedding_id)],
              index_version: ['版本 ' + (i + 1), time],
            }[type];
            // These version IDs come from publish_many, not the current active pointers.
            const state = type === 'index_version' && item.state === 'succeeded' ? 'published' : item.state;
            return <TableRow key={id}>
              <TableCell>{group.length > 1 && type !== 'index_version' && <Box component="span" color="text.secondary">{i + 1}. </Box>}
                {cells[0] ?? '—'}</TableCell>
              <TableCell>{cells[1] ?? '—'}</TableCell>
              <TableCell><StatusChip state={state} />
                {item.reused_from_run_number && <Typography display="block" variant="caption">
                  来自第{item.reused_from_run_number}次处理</Typography>}
              </TableCell>
            </TableRow>;
          })}</TableBody>
        </Table>
        {type === 'index_version' && <Typography variant="caption" color="text.secondary">
          序号仅用于区分本次处理的产物。发布记录不代表当前生效版本。
        </Typography>}
      </Box>;
    })}
  </Stack>;
}

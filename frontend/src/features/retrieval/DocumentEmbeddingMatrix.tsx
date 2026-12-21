import { useQueries, useQuery } from '@tanstack/react-query';
import { Box, Chip, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography } from '@mui/material';
import type { DocumentFreshness } from '../../api/v5Retrieval';
import { buildNames } from './ChunkBuildSelector';
import { buildEmbeddingQuery, embeddingCatalogQuery, searchableResources } from './documentEmbeddingChoices';

export function DocumentEmbeddingMatrix({ data, kbId }: {
  data: DocumentFreshness;
  kbId?: string;
}) {
  const catalog = useQuery(embeddingCatalogQuery());
  const queries = useQueries({
    queries: data.builds.map(build => buildEmbeddingQuery(data.document_id, build.build_id, kbId)),
  });
  const names = buildNames(data.builds);
  const models = new Map<string, string>();
  const add = (key: string, model: string) => models.set(key, model.split('/').pop() || model);
  if (data.default_profile) add(data.default_profile.profile_key, data.default_profile.model);
  if (!catalog.isError) catalog.data?.forEach(item => add(item.profile_key, item.model));

  const columns = data.builds.map((build, index) => {
    const query = queries[index];
    const resources = query.isError ? [] : searchableResources(build.build_id, query.data);
    resources.forEach(item => add(item.profile_key, item.model));
    const available = new Set(resources.map(item => item.profile_key));
    return (key: string) => {
      const primary = key === data.default_profile?.profile_key;
      if (primary && build.state === 'CURRENT') return '已是最新';
      if (available.has(key)) return '可检索';
      if (primary && build.reason === 'EMBEDDING_MISSING') return '未生成';
      if (primary && build.reason === 'MILVUS_RESOURCE_MISSING') return '索引不可用';
      if (query.isPending) return '加载中';
      if (query.isError || query.data?.build_id !== build.build_id) return '加载失败';
      return '不可用';
    };
  });

  const labels = [...models.values()];
  return (
    <Box mt={1.5}>
      {catalog.isError && <Typography variant="caption" color="error">模型列表加载失败，仅显示已知模型。</Typography>}
      {models.size === 0 ? (
        <Typography variant="body2" color="text.secondary">
          {catalog.isPending || queries.some(q => q.isPending) ? '正在加载模型…'
            : queries.some(q => q.isError) ? '加载检索资源失败' : '暂无可显示的模型'}
        </Typography>
      ) : (
        <TableContainer sx={{ borderRadius: 2, border: '1px solid #E2E8F0' }}>
          <Table size="small" aria-label="模型与当前有效 ChunkBuild 状态" sx={{
            tableLayout: 'fixed', minWidth: 160 + columns.length * 116,
            '& th, & td': { px: 1.5, py: 1, borderColor: '#F1F5F9', overflowWrap: 'anywhere' },
            '& thead th': { bgcolor: '#F8FAFC', fontWeight: 700, fontSize: 12.5, color: '#475569' },
            '& tbody tr:last-child > *': { borderBottom: 0 },
          }}>
            <TableHead>
              <TableRow>
                <TableCell scope="col" sx={{ width: '36%' }}>模型 / 切分策略</TableCell>
                {data.builds.map((build, index) => (
                  <TableCell key={build.build_id} scope="col" align="center">
                    {names[index]}
                    <Typography display="block" variant="caption" color="text.secondary">
                      {build.chunk_count} 个 Chunk
                    </Typography>
                  </TableCell>
                ))}
              </TableRow>
            </TableHead>
            <TableBody>
              {[...models].map(([key, model], index) => (
                <TableRow key={key}>
                  <TableCell component="th" scope="row">
                    {labels.indexOf(model) !== labels.lastIndexOf(model)
                      ? `${labels.slice(0, index + 1).filter(name => name === model).length} · ` : ''}
                    {model}
                    {key === data.default_profile?.profile_key && (
                      <Chip size="small" label="默认" sx={{ ml: 0.75, height: 20, bgcolor: '#EEF2FF', color: '#3730A3' }} />
                    )}
                  </TableCell>
                  {columns.map((status, i) => {
                    const label = status(key);
                    const ready = label === '已是最新' || label === '可检索';
                    return (
                      <TableCell key={data.builds[i].build_id} align="center">
                        <Typography variant="body2" color={ready ? '#047857' : 'text.secondary'}>
                          {label}
                        </Typography>
                      </TableCell>
                    );
                  })}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
      )}
    </Box>
  );
}

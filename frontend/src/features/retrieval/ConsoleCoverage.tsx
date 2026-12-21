import { useState } from 'react';
import { Box, Button, Collapse, LinearProgress, Stack, Typography } from '@mui/material';
import type { RetrievalCoverage } from '../../api/v5Retrieval';
import { Icon } from '../../components/ui';

export function DetailsButton({ label, open, toggle }: {
  label: string;
  open: boolean;
  toggle: () => void;
}) {
  return (
    <Button size="small" aria-expanded={open} onClick={toggle}
      endIcon={<Box display="flex" sx={{ transform: open ? 'rotate(-90deg)' : 'rotate(90deg)' }}>
        <Icon name="chevron" size={15} />
      </Box>}>
      {label}
    </Button>
  );
}

export function ConsoleCoverage({ data }: { data: RetrievalCoverage }) {
  const [open, setOpen] = useState(false);
  const total = data.authorized_document_count;
  const ready = data.searchable_document_count;
  const missing = total - ready;
  const rate = total ? ready / total * 100 : 0;
  const color = !total ? '#64748B' : !ready ? '#B91C1C' : missing ? '#B45309' : '#047857';
  const stats = [
    ['知识库', data.selected_kb_count], ['文档总数', total], ['可检索文档', ready],
    ['覆盖率', total ? `${Number(rate.toFixed(1))}%` : '—'],
  ];
  return (
    <Stack gap={1.5} data-testid="retrieval-console-coverage">
      <Typography component="h2" variant="h6">检索覆盖情况</Typography>
      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 92px), 1fr))', gap: 1 }}>
        {stats.map(([label, value], i) => (
          <Box key={label}>
            <Typography variant="body2" color="text.secondary">{label}</Typography>
            <Typography fontSize={22} fontWeight={700} color={i >= 2 ? color : 'text.primary'}>{value}</Typography>
          </Box>
        ))}
      </Box>
      <LinearProgress variant="determinate" aria-label="覆盖率" value={rate}
        sx={{ height: 6, borderRadius: 3, bgcolor: '#F1F5F9', '& .MuiLinearProgress-bar': { bgcolor: color } }} />
      {!total && <Typography variant="body2">所选知识库中暂无可访问的文档。</Typography>}
      {missing > 0 && (
        <Box>
          <Stack direction="row" justifyContent="space-between" alignItems="center" flexWrap="wrap">
            <Typography variant="body2" color={color}>
              {ready ? `${missing} 个文档暂不可检索` : `全部 ${total} 个文档暂不可检索`}
            </Typography>
            <DetailsButton label="查看详情" open={open} toggle={() => setOpen(!open)} />
          </Stack>
          <Collapse in={open} unmountOnExit>
            <Stack gap={0.5} mt={1} color="text.secondary">
              {data.missing_embedding_document_count > 0 && (
                <Typography variant="body2">
                  缺少对应 Embedding · {data.missing_embedding_document_count} 个文档
                  {data.no_chunk_build_document_count > 0 && `（其中 ${data.no_chunk_build_document_count} 个缺少对应切分策略）`}
                </Typography>
              )}
              {data.milvus_not_ready_document_count > 0 && (
                <Typography variant="body2">索引未就绪 · {data.milvus_not_ready_document_count} 个文档</Typography>
              )}
            </Stack>
          </Collapse>
        </Box>
      )}
    </Stack>
  );
}

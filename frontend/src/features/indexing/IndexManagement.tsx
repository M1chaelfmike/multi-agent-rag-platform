import { Stack } from '@mui/material';
import { useQuery } from '@tanstack/react-query';
import { knowledgeBasesApi } from '../../api/knowledgeBases';
import { KnowledgeBaseSelector } from '../../components/KnowledgeBaseSelector';
import { PageHeader, Panel, QueryStatus } from '../../components/ui';
import { scope } from '../../hooks/useQueries';
import { useUrlState } from '../../hooks/useUrlState';
import { Indexing } from './Indexing';

export function IndexManagement() {
  const { params, update } = useUrlState();
  const kbId = params.get('kb') ?? '';
  const kb = useQuery({ queryKey: [...scope.kb, 'detail', kbId], enabled: Boolean(kbId),
    queryFn: ({ signal }) => knowledgeBasesApi.get(kbId, signal) });
  return <Stack gap={2}>
    <PageHeader title="索引管理" />
    <Panel title="知识库">
      <Stack className="panel-body" sx={{ maxWidth: 560 }}>
        <KnowledgeBaseSelector value={kbId} onChange={(id) => update({ kb: id })} />
      </Stack>
    </Panel>
    {kbId && <QueryStatus query={kb} />}
    {kb.data && <Indexing key={kbId} kbId={kbId} readOnly={kb.data.status !== 'active'} />}
  </Stack>;
}

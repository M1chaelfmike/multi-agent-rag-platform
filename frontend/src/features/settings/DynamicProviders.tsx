import { useQuery } from '@tanstack/react-query';
import { Stack } from '@mui/material';
import { useCanonicalModels } from '../../hooks/useQueries';
import { api } from '../../api/client';
import { QueryStatus } from '../../components/ui';
import { DynamicService, type Saved } from './DynamicService';

type Provider = Saved & { id: 'local' | 'cloud' | 'deepseek' | 'dashscope'; display_name: string };
const path = '/settings/provider-runtime';

export function DynamicProviders({ readOnly = false }: { readOnly?: boolean }) {
  const query = useQuery({ queryKey: ['provider-runtime'],
    queryFn: ({ signal }) => api<{ providers: Provider[] }>(path, { signal }) });
  const registry = useCanonicalModels(!readOnly);
  return <Stack gap={1}>
    <QueryStatus query={query} />
    {query.data?.providers.map(item => <DynamicService key={item.id} name="provider" title={item.id === 'dashscope' ? '阿里云百炼' : item.display_name}
      providerId={item.id} modelCount={registry.isError ? undefined : registry.data?.models.filter(model => model.provider_id === item.id).length}
      id={'provider.' + (item.id === 'cloud' ? 'siliconflow' : item.id)} path={path + '/' + item.id} saved={item}
      readOnly={readOnly}
      reload={async () => { await query.refetch({ throwOnError: true }); }} />)}
  </Stack>;
}

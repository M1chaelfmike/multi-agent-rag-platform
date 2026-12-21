import { useQuery } from '@tanstack/react-query';
import { Alert, Button, Stack } from '@mui/material';
import { api } from '../../api/client';
import { ServiceSummary } from './ServiceSummary';
import { DynamicService, type Infrastructure, type Saved } from './DynamicService';

const titles = { minio: 'MinIO', milvus: 'Milvus', mineru: 'MinerU' };

export function DynamicInfrastructure({ readOnly = false }: { readOnly?: boolean }) {
  return <Stack gap={1.5}>{(Object.keys(titles) as Infrastructure[]).map(name =>
    <InfrastructureCard key={name} name={name} readOnly={readOnly} />)}</Stack>;
}

function InfrastructureCard({ name, readOnly }: { name: Infrastructure; readOnly: boolean }) {
  const path = '/settings/infrastructure-runtime/' + name;
  const query = useQuery({ queryKey: ['infrastructure-runtime', name], queryFn: ({ signal }) => api<Saved>(path, { signal }) });
  return <>
    {!query.data && <ServiceSummary name={name} state={query.isError ? '配置不可用' : '加载中'}>
      {query.isError ? '无法读取服务配置' : '正在加载…'}
    </ServiceSummary>}
    {query.isError && <Alert severity="error" action={<Button onClick={() => void query.refetch()}>重试</Button>}>
      无法刷新 {titles[name]} 配置，请重试。
    </Alert>}
    {query.data && <DynamicService name={name} title={titles[name]} id={'infrastructure.' + name} path={path} saved={query.data}
      readOnly={readOnly}
      reload={async () => { await query.refetch({ throwOnError: true }); }} />}
  </>;
}

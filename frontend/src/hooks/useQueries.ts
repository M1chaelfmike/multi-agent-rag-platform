import { useEffect, useRef } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { knowledgeBasesApi } from '../api/knowledgeBases';
import { modelsApi } from '../api/models';
import { canonicalModelsApi } from '../api/canonicalModels';
import { ApiError } from '../api/client';
import { vectorIndexesApi } from '../api/vectorIndexes';
import { processingRunsApi } from '../api/processingRuns';

export const active = (state?: string | null) => state === 'queued' || state === 'running';
export const scope = {
  kb: ['knowledge-bases'] as const,
  documents: ['documents'] as const,
  runs: ['processing-runs'] as const,
  models: ['models'] as const,
  providers: ['providers'] as const,
  adminSession: ['models', 'admin-session'] as const,
  globalDefaults: ['models', 'global-defaults'] as const,
  canonicalModels: ['models', 'canonical'] as const,
  canonicalRegistry: ['models', 'canonical', 'registry'] as const,
  canonicalDefaults: ['models', 'canonical', 'defaults'] as const,
  retrievalDefaults: ['retrieval-defaults'] as const,
  modelEvents: (id: string) => ['models', 'events', id] as const,
  modelDisableImpact: (id: string) => ['models', 'disable-impact', id] as const,
  embedding: (id: string) => ['embedding', id] as const,
  indexes: (id: string) => ['vector-indexes', id] as const,
  jobs: (id: string) => ['vector-index-jobs', id] as const,
};
export const useModelChoices = () => useQuery({
  queryKey: [...scope.models, 'choices'],
  queryFn: ({ signal }) => modelsApi.choices(signal),
});
export const useModels = (includeHidden = false) => useQuery({
  queryKey: includeHidden ? [...scope.models, 'include-hidden'] : scope.models,
  queryFn: ({ signal }) => includeHidden ? modelsApi.list({ include_hidden: true, signal }) : modelsApi.list(signal),
});
export const useProviders = () => useQuery({
  queryKey: scope.providers,
  queryFn: ({ signal }) => modelsApi.providers(signal),
  retry: false,
});
export const useAdminSession = () => useQuery({
  queryKey: scope.adminSession,
  queryFn: ({ signal }) => modelsApi.adminSession(signal),
  retry: false,
  staleTime: 30000,
});
export const useGlobalDefaults = () => useQuery({
  queryKey: scope.globalDefaults,
  queryFn: ({ signal }) => modelsApi.globalDefaults(signal),
  retry: false,
});
// The canonical management endpoints are admin-only. Do not fall back to
// legacy rows, and never expose cached management data after authorization loss.
function canReadCanonical(authenticated: boolean, error: unknown) {
  return authenticated && !(error instanceof ApiError && (error.status === 401 || error.status === 403));
}
export function useCanonicalModels(authenticated: boolean) {
  const query = useQuery({
    queryKey: scope.canonicalRegistry,
    enabled: authenticated,
    queryFn: ({ signal }) => canonicalModelsApi.list(signal),
    retry: false,
    gcTime: 0,
  });
  return { ...query, data: canReadCanonical(authenticated, query.error) ? query.data : undefined };
}
export function useCanonicalDefaults(authenticated: boolean) {
  const query = useQuery({
    queryKey: scope.canonicalDefaults,
    enabled: authenticated,
    queryFn: ({ signal }) => canonicalModelsApi.defaults(signal),
    retry: false,
    gcTime: 0,
  });
  return { ...query, data: canReadCanonical(authenticated, query.error) ? query.data : undefined };
}
export const useRetrievalDefaults = (enabled = true) => useQuery({
  queryKey: scope.retrievalDefaults,
  enabled,
  queryFn: ({ signal }) => knowledgeBasesApi.defaults(signal),
  retry: false,
});
function useIndexRefresh(id: string | undefined, busy: boolean | undefined, enabled = true) {
  const client = useQueryClient();
  const previous = useRef<{ id?: string; busy?: boolean }>({});
  useEffect(() => {
    if (!enabled || busy === undefined) return;
    if (id && previous.current.id === id && previous.current.busy && !busy) {
      void client.invalidateQueries({ queryKey: scope.indexes(id) });
      void client.invalidateQueries({ queryKey: ['studio', 'indexed-count'] });
    }
    previous.current = { id, busy };
  }, [id, busy, enabled, client]);
}
export function useEmbedding(id?: string, poll = true) {
  const query = useQuery({
    queryKey: scope.embedding(id ?? ''),
    queryFn: ({ signal }) => vectorIndexesApi.state(id!, signal),
    enabled: Boolean(id),
    refetchInterval: (state) => poll && active(state.state.data?.rebuild?.status) ? 4000 : false,
  });
  useIndexRefresh(id, query.data ? active(query.data.rebuild?.status) : undefined, poll);
  return query;
}
export const useIndexes = (id?: string) => useQuery({
  queryKey: scope.indexes(id ?? ''), queryFn: ({ signal }) => vectorIndexesApi.list(id!, signal), enabled: Boolean(id),
});
export function useIndexJobs(id?: string) {
  const query = useQuery({
    queryKey: scope.jobs(id ?? ''), queryFn: ({ signal }) => vectorIndexesApi.jobs(id!, signal), enabled: Boolean(id),
    refetchInterval: (state) => state.state.data?.items.some((item) => active(item.status)) ? 4000 : false,
  });
  useIndexRefresh(id, query.data?.items.some((item) => active(item.status)));
  return query;
}
export const useRuns = (params: Parameters<typeof processingRunsApi.list>[0], enabled = true) => useQuery({
  queryKey: [...scope.runs, 'list', params], queryFn: ({ signal }) => processingRunsApi.list(params, signal), enabled,
  refetchInterval: (query) => query.state.data?.items.some((item) => active(item.status)) ? 4000 : false,
});
export const useRun = (id?: string | null) => useQuery({
  queryKey: [...scope.runs, 'detail', id], queryFn: ({ signal }) => processingRunsApi.get(id!, signal),
  enabled: Boolean(id), refetchInterval: (query) => {
    const run = query.state.data;
    if (active(run?.status) || run?.auto_index?.some((request) => active(request.status) || request.status === 'pending')) return 3000;
    return run?.auto_index?.some((request) => request.status === 'waiting') ? 10000 : false;
  },
});

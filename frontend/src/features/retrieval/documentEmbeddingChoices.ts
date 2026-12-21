import { queryOptions } from '@tanstack/react-query';
import { v5RetrievalApi } from '../../api/v5Retrieval';
import type {
  BuildEmbeddingsResponse, DocumentFreshness, EmbeddingOption, EmbeddingProfileView,
} from '../../api/v5Retrieval';

// The console endpoint is scoped to the signed-in user. Document and KB ACLs
// are checked separately by buildEmbeddingQuery.
export function retrievalConsoleQuery() {
  return queryOptions({
    queryKey: ['v5-retrieval-console-options'],
    queryFn: ({ signal }) => v5RetrievalApi.consoleOptions(signal),
    retry: false,
  });
}

export function embeddingCatalogQuery() {
  return queryOptions({
    ...retrievalConsoleQuery(),
    select: options => options.embedding_profiles,
  });
}

export function buildEmbeddingQuery(documentId: string, buildId: string, kbId?: string) {
  return queryOptions({
    queryKey: ['v5-document-retrieval-embeddings', documentId, buildId, kbId ?? null],
    queryFn: ({ signal }) => v5RetrievalApi.buildEmbeddings(documentId, buildId, kbId, signal),
    enabled: Boolean(documentId && buildId),
    retry: false,
  });
}

export function searchableResources(buildId: string, response?: BuildEmbeddingsResponse) {
  if (response?.build_id !== buildId) return [];
  const resources: EmbeddingOption[] = [];
  const seen = new Set<string>();
  // profile_key identifies the complete vector space. Only the build API grants searchability.
  for (const item of response.items) {
    if (item.build_id !== buildId || !item.searchable || item.dimension !== item.index_dimension
      || seen.has(item.embedding_id)) continue;
    seen.add(item.embedding_id);
    resources.push(item);
  }
  return resources;
}

interface Choice {
  resource?: EmbeddingOption;
  name: string;
  key: string;
  badge?: string;
}

export function documentEmbeddingChoices(
  buildId: string,
  response: BuildEmbeddingsResponse | undefined,
  profiles: EmbeddingProfileView[],
  freshness: DocumentFreshness,
): Choice[] {
  if (!response || response.build_id !== buildId) return [];
  const choices: Choice[] = [];
  const covered = new Set<string>();
  for (const item of searchableResources(buildId, response)) {
    covered.add(item.profile_key);
    choices.push({
      resource: item, key: item.embedding_id, name: item.model.split('/').pop() || item.model,
      badge: item.is_default_profile ? '默认' : undefined,
    });
  }
  const build = freshness.builds.find(item => item.build_id === buildId);
  for (const profile of profiles) {
    if (covered.has(profile.profile_key)) continue;
    covered.add(profile.profile_key);
    const reason = profile.profile_key === freshness.default_profile?.profile_key ? build?.reason : null;
    choices.push({
      key: profile.profile_key, name: profile.model.split('/').pop() || profile.model,
      badge: reason === 'EMBEDDING_MISSING' ? '未生成'
        : reason === 'MILVUS_RESOURCE_MISSING' ? '索引不可用' : '不可用',
    });
  }
  const counts = new Map<string, number>();
  for (const choice of choices) counts.set(choice.name, (counts.get(choice.name) ?? 0) + 1);
  const positions = new Map<string, number>();
  for (const choice of choices) {
    if (counts.get(choice.name) === 1) continue;
    const position = (positions.get(choice.name) ?? 0) + 1;
    positions.set(choice.name, position);
    choice.name = `${position} · ${choice.name}`;
  }
  return choices;
}

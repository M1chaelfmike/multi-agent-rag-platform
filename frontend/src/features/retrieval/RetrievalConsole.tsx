import { useRetrievalControls } from './RetrievalControls';
import { useEffect, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Alert, Autocomplete, Box, Button, Chip, Skeleton, Stack, Switch,
  TextField, Tooltip, Typography,
} from '@mui/material';
import { v5RetrievalApi, type ChunkerOption } from '../../api/v5Retrieval';
import { Icon, PageHeader, Panel, QueryStatus } from '../../components/ui';
import { EmbeddingProfileSelector, shortModel } from './EmbeddingProfileSelector';
import { ConsoleCoverage } from './ConsoleCoverage';
import { retrievalConsoleQuery } from './documentEmbeddingChoices';
import { RetrievalResultList, type ExecutedSearch } from './RetrievalResultList';

function strategyLabel(item: ChunkerOption) {
  return item.display_name + ' · ' + item.strategy_revision;
}

export function RetrievalConsole() {
  const [selectedKbIds, setSelectedKbIds] = useState<string[]>([]);
  const [keyword, setKeyword] = useState('');
  const [chosenProfile, setProfile] = useState('');
  const [query, setQuery] = useState('');
  const [diversify, setDiversify] = useState(false);
  const [touched, setTouched] = useState(false);
  const optionsQuery = useQuery(retrievalConsoleQuery());
  const options = optionsQuery.data;
  const profiles = options?.embedding_profiles ?? [];
  const chunkers = options?.chunkers.filter(item => item.strategy_id === 'cdp_native' && item.strategy_revision.startsWith('1+s7.9')) ?? [];
  const libraries = options?.knowledge_bases ?? [];
  const selected = selectedKbIds.flatMap(id => libraries.find(kb => kb.id === id) ?? []);
  const profileKey = (profiles.find(p => p.profile_key === chosenProfile)
    ?? profiles.find(p => p.profile_key === options?.default_profile_key)
    ?? profiles.find(p => p.is_default) ?? profiles[0])?.profile_key ?? '';
  const strategy = chunkers[0];
  const chunkerId = strategy?.strategy_id ?? '';
  const scope = { kb_ids: selected.map(kb => kb.id), profile_key: profileKey, chunker_id: chunkerId };
  const scopeKey = JSON.stringify([[...scope.kb_ids].sort(), profileKey, chunkerId, strategy?.strategy_revision]);
  const validScope = Boolean(selected.length && profileKey && chunkerId);
  const coverage = useQuery({
    queryKey: ['v5-retrieval-console-coverage', scopeKey],
    queryFn: ({ signal }) => v5RetrievalApi.consoleCoverage(scope, signal),
    enabled: validScope,
    retry: false,
    staleTime: 3000,
  });
  const reranker = options?.reranker;
  const controls = useRetrievalControls(options, Boolean(reranker?.available));
  const rerank = controls.params.rerank;
  const search = useMutation({
    mutationFn: async (): Promise<ExecutedSearch> => ({
      result: await v5RetrievalApi.consoleSearch({
        ...scope, query: query.trim(), ...controls.params,
        ...(controls.mode === 'hybrid' && diversify ? { diversify_documents: true } : {}),
      }),
      strategy: strategyLabel(strategy),
      libraries: selected,
      reranker: rerank ? reranker?.model : undefined,
    }),
  });
  const busy = search.isPending;
  const { reset: clearResults } = search;
  useEffect(() => { clearResults(); }, [clearResults, controls.mode, scopeKey, diversify]);
  const ready = validScope && coverage.isSuccess && !coverage.isFetching
    && coverage.data.coverage.searchable_document_count > 0
    && query.trim().length > 0 && controls.valid && !busy;
  const reset = () => {
    setSelectedKbIds([]);
    setKeyword('');
    setProfile('');
    setQuery('');
    setTouched(false);
    setDiversify(false);
    controls.reset();
    search.reset();
  };

  return (
    <Box sx={{ containerType: 'inline-size', minWidth: 0, overflowWrap: 'anywhere',
      '& button': { whiteSpace: 'nowrap' },
      '& .MuiSelect-select': { minWidth: 0, pr: '36px !important' } }}>
      <PageHeader title="检索实验台" />
      <Box sx={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: 2.25, alignItems: 'start',
        '@container (min-width: 820px)': { gridTemplateColumns: 'clamp(360px, 34%, 400px) minmax(0, 1fr)' } }}>
        <Panel title="检索配置">
          <Stack component="form" className="panel-body" gap={2} onSubmit={event => {
            event.preventDefault();
            if (ready) search.mutate();
          }}>
            <QueryStatus query={optionsQuery} />
            <Autocomplete multiple size="small" disableCloseOnSelect
              options={libraries} value={selected} inputValue={keyword} disabled={!options || busy}
              getOptionLabel={kb => kb.name} getOptionKey={kb => kb.id}
              isOptionEqualToValue={(a, b) => a.id === b.id}
              onInputChange={(_, text) => setKeyword(text)}
              onChange={(_, values) => {
                setSelectedKbIds(values.map(kb => kb.id));
                search.reset();
              }}
              noOptionsText="没有匹配的知识库"
              renderInput={params => <TextField {...params} label="知识库"
                placeholder={selected.length ? undefined : '搜索并选择知识库'} />}
              renderOption={(props, kb, state) => {
                const { key, ...rest } = props;
                return (
                  <li key={key} {...rest}>
                    <Typography noWrap title={kb.name} variant="body2">{kb.name}</Typography>
                    {state.selected && <Box ml="auto" color="primary.main">✓</Box>}
                  </li>
                );
              }}
              renderValue={(values, getProps) => {
                const { key, ...props } = getProps({ index: 0 });
                return [
                  <Tooltip key={key} title={values[0].name}>
                    <Chip {...props} label={values[0].name} size="small" sx={{ maxWidth: '60%' }} />
                  </Tooltip>,
                  values.length > 1 && (
                    <Tooltip key="more" title={values.slice(1).map(kb => kb.name).join('、')}>
                      <Chip size="small" label={`+${values.length - 1}`} />
                    </Tooltip>
                  ),
                ];
              }}
            />
            <EmbeddingProfileSelector profiles={profiles} value={profileKey} disabled={busy || !options}
              onChange={key => { setProfile(key); search.reset(); }} />
            <TextField size="small" label="切分策略" value={strategy ? strategyLabel(strategy) : ''}
              slotProps={{ input: { readOnly: true }, inputLabel: { shrink: true } }} />
            {options && (!profiles.length || !chunkers.length) && (
              <Alert severity="warning">{!profiles.length ? '暂无可用的 Embedding 模型' : '暂无可用的切分策略'}</Alert>
            )}
            <TextField label="查询内容" placeholder="请输入需要检索的问题……" multiline minRows={4}
              value={query} onChange={event => setQuery(event.target.value)} disabled={busy}
              onBlur={() => setTouched(true)} error={touched && !query.trim()}
              helperText={touched && !query.trim() ? '请输入查询内容' : undefined}
              slotProps={{ inputLabel: { shrink: true }, htmlInput: { maxLength: 8000 } }}
              data-testid="retrieval-console-query" />
            {controls.controls(busy)}
            {controls.mode === 'hybrid' && <Box>
              <Stack component="label" direction="row" justifyContent="space-between" alignItems="center">
                <Typography variant="body2">多文档对比</Typography>
                <Switch checked={diversify} disabled={busy} onChange={event => setDiversify(event.target.checked)} />
              </Stack>
              <Typography variant="caption" color="text.secondary">
                融合和重排时降低同篇后续片段的优先级。可将两路 TopK 调至 50，融合 TopK 设为 20。
              </Typography>
            </Box>}
            <Box>
              <Stack component="label" direction="row" justifyContent="space-between" alignItems="center">
                <Typography variant="body2">启用重排</Typography>
                <Switch checked={rerank} disabled={!reranker?.available || busy}
                  onChange={event => controls.setRerank(event.target.checked)} />
              </Stack>
              {rerank && reranker && (
                <Typography variant="body2" noWrap color="text.secondary" title={reranker.model}>
                  {shortModel(reranker.model || reranker.display_name)}
                </Typography>
              )}
              {options && !reranker?.available && <Typography variant="caption" color="text.secondary">暂无可用的重排模型</Typography>}
            </Box>
            <Stack direction="row" gap={1.5}>
              <Button type="submit" variant="contained" disabled={!ready} sx={{ flex: 1 }}
                startIcon={<Icon name="search" size={16} />}>{busy ? '检索中…' : '开始检索'}</Button>
              <Button variant="outlined" disabled={busy} onClick={reset}>重置</Button>
            </Stack>
          </Stack>
        </Panel>
        <Stack minWidth={0} gap={2}>
          {validScope && (
            <Panel>
              <Box className="panel-body">
                {coverage.isError ? (
                  <Alert severity="error" action={<Button onClick={() => void coverage.refetch()}>重试</Button>}>
                    覆盖情况加载失败。{coverage.error.message}
                  </Alert>
                ) : coverage.isFetching || !coverage.data ? (
                  <Skeleton variant="rounded" height={124} aria-label="正在加载覆盖情况" />
                ) : <ConsoleCoverage key={scopeKey} data={coverage.data.coverage} />}
              </Box>
            </Panel>
          )}
          <Panel>
            <Box className="panel-body">
              {busy ? <Stack gap={1} role="status">正在检索…<Skeleton variant="rounded" height={144} /></Stack>
                : search.isError ? <Alert severity="error">检索失败。{search.error.message}</Alert>
                : search.data ? <RetrievalResultList execution={search.data} />
                : (
                  <Stack alignItems="center" justifyContent="center" minHeight={300} textAlign="center" gap={1}>
                    <Box color="primary.main" bgcolor="#EEF2FF" p={1.75} borderRadius="50%" display="flex">
                      <Icon name="search" size={26} />
                    </Box>
                    <Typography variant="h6">开始检索</Typography>
                    <Typography variant="body2" color="text.secondary">
                      选择知识库并输入查询内容，查看相关文档片段。
                    </Typography>
                  </Stack>
                )}
            </Box>
          </Panel>
        </Stack>
      </Box>
    </Box>
  );
}

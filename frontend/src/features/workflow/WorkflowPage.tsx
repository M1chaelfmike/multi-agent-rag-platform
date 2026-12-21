import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Button, Stack } from '@mui/material';
import { ApiError } from '../../api/client';
import { workflows, type RunSummary, type Scheme } from '../../api/workflows';
import { useAuth } from '../../hooks/useAuth';
import { WorkflowWorkbench } from './WorkflowWorkbench';
import { automatic, type Selection } from './SourcePicker';
import { active, readRun, summary } from './adapter';
import { fromScheme, issuesFrom, officialDraft, trial, type WorkbenchMode } from './config';
import { follow } from './events';
import type { Catalog, FieldIssue, RunView, SchemeDraft } from './view';

export function WorkflowPage() {
  const auth = useAuth();
  if (auth.role !== 'ADMIN' && auth.role !== 'SUPER_ADMIN') return null;
  return <Workspace key={JSON.stringify([auth.principal_id, auth.role, auth.can_view_confidential])} />;
}

async function pages<T>(load: (offset: number, limit: number) => Promise<T[]>, signal: AbortSignal) {
  const rows: T[] = [];
  while (true) {
    signal.throwIfAborted();
    const page = await load(rows.length, 100);
    rows.push(...page);
    if (page.length < 100) return rows;
  }
}

function Workspace() {
  const [catalog, setCatalog] = useState<Catalog>();
  const [schemes, setSchemes] = useState<Scheme[]>([]);
  const [mode, setMode] = useState<WorkbenchMode>('workflow');
  const [edits, setEdits] = useState<Partial<Record<WorkbenchMode, SchemeDraft>>>({});
  const draft = edits[mode] ?? (catalog && officialDraft(mode, schemes, catalog.defaults));
  const [question, setQuestion] = useState('');
  const [selection, setSelection] = useState<Selection>(automatic);
  const [history, setHistory] = useState<RunSummary[]>([]);
  const [historyId, setHistoryId] = useState<string>();
  const [past, setPast] = useState<RunView>();
  const [live, setLive] = useState<RunView>();
  const [locked, lock] = useState(false);
  const [issues, setIssues] = useState<FieldIssue[]>([]);
  const [error, setError] = useState('');
  const [conflict, setConflict] = useState(false);
  const [notice, setNotice] = useState('');
  const [connection, setConnection] = useState('');
  const [stopping, setStopping] = useState(false);
  const [reload, setReload] = useState(0);
  const lifecycle = useRef<AbortController | null>(null);
  const subscription = useRef<AbortController | null>(null);
  const reading = useRef<AbortController | null>(null);
  const pending = useRef<{ body: string; key: string } | null>(null);

  const fail = useCallback((reason: unknown) => {
    if (reason instanceof ApiError) {
      if (reason.status === 401 || reason.status === 403) {
        subscription.current?.abort();
        reading.current?.abort();
        lifecycle.current?.abort();
        setCatalog(undefined);
        setLive(undefined);
        setPast(undefined);
        setEdits({});
        setMode('workflow');
        setHistory([]);
        setSchemes([]);
        setHistoryId(undefined);
        setQuestion('');
        setSelection(automatic);
        setConnection('');
        setNotice('');
        pending.current = null;
        setError('会话或访问权限已变化，请重新确认身份。');
        return;
      }
      if (reason.status === 404) return setError('记录或原文已不可用，或当前身份不再有权访问。');
      if (reason.status === 410) return setError('历史执行详情已过期。');
      if (reason.status === 409 && typeof reason.detail === 'object' && reason.detail &&
        'code' in reason.detail && reason.detail.code === 'SCHEME_VERSION_CONFLICT') {
        setConflict(true);
        return setError('版本冲突，未覆盖服务器数据。请重新加载方案并核对更改。');
      }
      if (reason.status === 422) setIssues(issuesFrom(reason.detail));
    }
    setError(reason instanceof Error ? reason.message : '请求失败，请重试。');
  }, []);

  useEffect(() => {
    const root = new AbortController();
    lifecycle.current = root;
    const { signal } = root;
    Promise.all([workflows.capabilities(), pages(workflows.schemes, signal), pages(workflows.history, signal)])
      .then(([capabilities, list, records]) => {
        if (signal.aborted) return;
        setCatalog(capabilities);
        setSchemes(list);
        setHistory(records);
      }).catch(reason => { if (!signal.aborted) fail(reason); });
    return () => {
      root.abort();
      reading.current?.abort();
      subscription.current?.abort();
    };
  }, [reload, fail]);

  function clear() {
    setError('');
    setConflict(false);
    setIssues([]);
    setNotice('');
  }

  async function action(task: (signal: AbortSignal) => Promise<void>) {
    const signal = lifecycle.current?.signal;
    if (!signal || signal.aborted || locked) return;
    clear();
    lock(true);
    try { await task(signal); }
    catch (reason) { if (!signal.aborted) fail(reason); }
    finally { if (!signal.aborted) lock(false); }
  }

  function replay(id?: string) {
    reading.current?.abort();
    setHistoryId(id);
    setPast(undefined);
    setError('');
    if (!id) return;
    if (history.find(row => row.run_id === id)?.details_available === false) {
      setError('历史执行详情已过期，仅保留执行摘要。');
      return;
    }
    const controller = new AbortController();
    reading.current = controller;
    readRun(id, controller.signal).then(({ run }) => {
      if (!controller.signal.aborted) setPast(run);
    }).catch(reason => { if (!controller.signal.aborted) fail(reason); });
  }

  function observe(initial: RunView) {
    subscription.current?.abort();
    const controller = new AbortController();
    subscription.current = controller;
    const { signal } = controller;
    setLive(initial.graphVersion === 's8.2' && !active(initial.status) ? { ...initial, finalizing: true } : initial);
    setStopping(false);
    setConnection('');
    follow(initial, signal, run => {
      if (!signal.aborted) setLive(run);
    }, message => { if (!signal.aborted) setConnection(message); })
      .then(async () => {
        if (signal.aborted) return;
        setStopping(false);
        try {
          const records = await pages(workflows.history, signal);
          if (!signal.aborted) setHistory(records);
        } catch (reason) { if (!signal.aborted) fail(reason); }
      }).catch(reason => {
        if (signal.aborted) return;
        setLive(undefined);
        setStopping(false);
        setConnection('');
        fail(reason);
      });
  }

  if (!catalog || !draft) return error ? <Alert severity="error" action={<Button onClick={() => {
    clear(); lock(false); setStopping(false); setReload(value => value + 1);
  }}>重新加载</Button>}>{error}</Alert> : <div role="status">正在加载工作流配置…</div>;

  const load = () => action(async signal => {
    const list = await pages(workflows.schemes, signal);
    signal.throwIfAborted();
    setSchemes(list);
    setEdits(other => ({ ...other, [mode]: undefined }));
  });

  function save(next: SchemeDraft) {
    return action(async signal => {
      const body = { name: next.name, description: next.description ?? '', config: next.settings };
      const saved = next.id && next.version != null
        ? await workflows.update(next.id, { ...body, row_version: next.version })
        : await workflows.create(body);
      signal.throwIfAborted();
      setSchemes(list => [saved, ...list.filter(row => row.scheme_id !== saved.scheme_id)]);
      setEdits(other => ({ ...other, [mode]: fromScheme(saved) }));
      setNotice('已保存全局方案');
    });
  }

  function validate(next: SchemeDraft, input?: string) {
    return action(async signal => {
      const request = trial(next);
      if (selection.kind !== 'auto') {
        if (!selection.items.length) return setError('请先选择资料或恢复自动选择。');
        request.source_scope = { kind: selection.kind, ids: selection.items.map(item => item.id) };
      }
      const checked = await workflows.validate(request);
      signal.throwIfAborted();
      if (!checked.valid) {
        if (checked.errors.some(error => error.code === 'SOURCE_SCOPE_UNAVAILABLE')) {
          return setError('所选资料已失效、不可检索或无法访问，请重新选择资料范围。');
        }
        setIssues(checked.errors);
        setError('配置预检未通过，请检查标记字段。');
        return;
      }
      if (input == null) {
        setNotice('配置预检通过 · ' + Object.values(checked.snapshot.bindings).map(binding => binding.model).join(' / '));
        return;
      }
      const body = { ...request, question: input };
      const serialized = JSON.stringify(body);
      if (pending.current?.body !== serialized) pending.current = { body: serialized, key: crypto.randomUUID() };
      const receipt = await workflows.enqueue(body, pending.current.key);
      signal.throwIfAborted();
      pending.current = null;
      observe({ id: receipt.run_id, question: input, scheme: next.name, started: '',
        graphVersion: receipt.graph_version, snapshot: checked.snapshot,
        status: receipt.status, links: [], steps: {}, evidence: [] });
    });
  }

  async function stop() {
    const signal = subscription.current?.signal;
    if (!live || live.finalizing || !signal || signal.aborted || stopping) return;
    setStopping(true);
    try {
      const receipt = await workflows.cancel(live.id);
      if (signal.aborted) return;
      if (!active(receipt.status)) observe({ ...live, status: receipt.status });
      else setLive(current => current && active(current.status) ? { ...current, status: receipt.status } : current);
    } catch (reason) {
      if (!signal.aborted) { setStopping(false); fail(reason); }
    }
  }

  return <Stack gap={1.5}>
    {!catalog.executor_available && <Alert severity="warning">执行器尚未就绪。提交仅会入队，尚未开始推理。</Alert>}
    {error && <Alert severity="error" action={conflict && !historyId ?
      <Button color="inherit" onClick={load}>重新加载方案</Button> : undefined}>{error}</Alert>}
    {!!notice && !historyId && <Alert severity="success">{notice}</Alert>}
    {!!connection && !historyId && <Alert severity="info">{connection}</Alert>}
    {!historyId && live?.status === 'queued' && <Alert severity="info">已排队，等待执行器接收。</Alert>}
    <WorkflowWorkbench catalog={catalog} draft={draft} issues={issues} locked={locked}
      selection={selection} onSelection={value => { clear(); setSelection(value); }} onAccessError={fail}
      schemes={schemes.map(item => ({ id: item.scheme_id, name: item.name, createdBy: item.created_name,
        createdAt: new Date(item.created_at).toLocaleString(), updatedBy: item.updated_name, updatedAt: new Date(item.updated_at).toLocaleString() }))}
      onMode={value => { clear(); setMode(value); }} onSave={save}
      onChange={value => { clear(); setEdits(other => ({ ...other, [mode]: value })); }}
      history={history.map(row => summary(row, schemes.find(s => s.scheme_id === row.scheme_id)?.name))}
      onHistory={replay} historyId={historyId} historyUnavailable={!!error} question={question} onQuestion={setQuestion}
      onValidate={() => validate(draft)} onRun={(input, next) => validate(next, input)}
      run={historyId ? past : live} running={active(live?.status) || !!live?.finalizing}
      stopping={stopping || live?.status === 'cancelling' || live?.finalizing} onStop={stop} />
  </Stack>;
}

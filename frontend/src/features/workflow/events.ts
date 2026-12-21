import { ApiError } from '../../api/client';
import { workflows, type WorkflowEvent } from '../../api/workflows';
import { active, applyEvent, readEvidence, readRun, withNodeDetail } from './adapter';
import { isAgentRole, type RunView } from './view';

async function* frames(body: ReadableStream<Uint8Array>) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) return;
      buffer += decoder.decode(chunk.value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop()!;
      for (const block of blocks) {
        const data = block.split(/\r?\n/).filter(line => line.startsWith('data:')).map(line => line.slice(5)).join('\n');
        if (data) yield JSON.parse(data) as WorkflowEvent;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}

function pause(ms: number, signal: AbortSignal) {
  return new Promise<void>(resolve => {
    const timer = setTimeout(done, ms);
    function done() {
      clearTimeout(timer);
      signal.removeEventListener('abort', done);
      resolve();
    }
    signal.addEventListener('abort', done, { once: true });
  });
}

// Use streaming fetch so cursor errors and authorization failures remain distinguishable.
export async function follow(initial: RunView, signal: AbortSignal, render: (run: RunView) => void,
  connection: (message: string) => void) {
  let run = initial;
  let cursor = 0;
  let restore = !active(initial.status);
  let delay = 500;
  while (!signal.aborted) {
    try {
      if (restore) {
        const snapshot = await readRun(initial.id, signal);
        signal.throwIfAborted();
        run = snapshot.run;
        cursor = snapshot.cursor;
        render(run);
        connection('');
        if (!active(run.status)) return;
        restore = false;
      }
      const response = await fetch(workflows.eventsUrl(initial.id, cursor), {
        signal, credentials: 'same-origin', headers: { Accept: 'text/event-stream' }, cache: 'no-store',
      });
      if (response.status === 409 || response.status === 410) {
        restore = true;
        connection('事件游标已失效，正在恢复执行详情');
        continue;
      }
      if (!response.ok) throw new ApiError(response.status, null);
      if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) throw new ApiError(401, null);
      connection('');
      for await (const event of frames(response.body)) {
        signal.throwIfAborted();
        if (event.run_id !== run.id || !Number.isSafeInteger(event.seq) || event.seq <= cursor) continue;
        if (event.seq !== cursor + 1) { restore = true; break; }
        cursor = event.seq;
        delay = 500;
        run = applyEvent(run, event);
        if (!active(run.status)) {
          // The event is only a status update. Delivery and citations come from the authorized run detail.
          render(run.graphVersion === 's8.2' ? { ...run, finalizing: true } : run);
          restore = true;
          break;
        }
        render(run);
        const agent = event.node_key && isAgentRole(event.node_key);
        const needStart = agent && event.kind === 'node.started' && !event.payload.agent;
        if (event.execution_id && (needStart || ['node.completed', 'node.degraded', 'node.failed', 'node.cancelled'].includes(event.kind))) {
          const detail = await workflows.node(run.id, event.execution_id);
          signal.throwIfAborted();
          run = withNodeDetail(run, detail);
          render(run);
          const refs = agent ? run.agentSteps?.find(item => item.execution === detail.execution_id)?.report?.refs : undefined;
          if (refs?.length) {
            const next = { ...run, evidence: [...run.evidence], unavailableRefs: [...run.unavailableRefs ?? []] };
            await readEvidence(next, refs, signal);
            signal.throwIfAborted();
            run = next;
            render(run);
          }
        }
      }
      if (restore) continue;
    } catch (error) {
      if (signal.aborted) return;
      if (error instanceof ApiError && error.status < 500 && error.status !== 429) throw error;
    }
    if (signal.aborted) return;
    // Include details if the stream failed after advancing a sequence but before fetching its node.
    if (run.graphVersion === 's8.2') restore = true;
    connection('事件连接中断，正在恢复');
    await pause(delay, signal);
    delay = Math.min(10000, delay * 2);
  }
}

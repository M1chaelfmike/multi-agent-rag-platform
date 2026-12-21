import { describe, expect, it } from 'vitest';
import type { HistoryEvent } from '../../src/api/documentManagement';
import { formatActor } from '../../src/api/taskCenter';
import { errorText, failure, historyTasks, resultLines } from '../../src/features/processing/history';

function event(id: string, kind: string, fields: Partial<HistoryEvent> = {}): HistoryEvent {
  return {
    event_id: id, kind, job_id: 'a', source_version_id: 'v2', parent_id: null,
    created_at: '2026-12-18T02:00:0' + id[0] + 'Z', state: 'succeeded', detail: {}, ...fields,
  };
}

describe('complete document ledger', () => {
  it.each([
    ['PARSE_BUNDLE_TOO_LARGE', '解析归档超过 32 MiB', '保留原件'],
    ['EMBEDDING_INPUT_INVALID_OR_TOO_LARGE', '检索文本无效', '从文档切分阶段重新处理'],
  ])('offers recovery guidance for %s without leaking input', (code, summary, guidance) => {
    expect(failure(code)).toContain(summary);
    const text = errorText({ error_code: code, error_message: 'private-source-content' });
    expect(text).toContain(code);
    expect(text).toContain(guidance);
    expect(text).not.toContain('private-source-content');
  });

  it('keeps attempts and repeated events distinct across an explicit retry', () => {
    const job = event('1', 'processing_job', {
      attempts: ['failed', 'succeeded'].map((state, i) => ({
        stage_row_id: 's', attempt_row_id: String(i), stage: 'CHUNK', attempt_number: i + 1,
        started_at: null, finished_at: null, duration_ms: 0, state, error_code: i ? null : 'ReadTimeout',
      })),
    });
    const first = event('2', 'stage.failed', { stage: 'CHUNK', attempt_number: 1, state: 'failed' });
    const retry = event('3', 'run.retried', { state: 'queued' });
    const done = event('4', 'stage.succeeded', { stage: 'CHUNK', attempt_number: 2 });
    const tasks = historyTasks([done, first, job, retry, retry, { ...done, event_id: '4b' }]);
    expect(tasks).toHaveLength(1);
    const { groups } = tasks[0];
    expect(groups).toHaveLength(2);
    expect(groups[0].rows[0]).toMatchObject({ error_code: 'ReadTimeout', state: 'failed', events: [first] });
    expect(groups[1].rows[0].events.map(e => e.event_id)).toEqual(['4', '4b']);
    expect(tasks[0].job.state).toBe('succeeded');
  });

  it('keeps child jobs, missing links, source versions and independent events separate', () => {
    const rows = [
      event('1', 'processing_job', { run_number: 1 }),
      event('2', 'processing_job', { parent_job_id: 'a', job_id: 'b', state: 'failed' }),
      event('3', 'upload', { job_id: null }),
      event('4', 'stage.failed', { source_version_id: 'v1' }),
      event('5', 'embedding.refresh.completed', { job_id: null }),
    ];
    const tasks = historyTasks(rows);
    expect(tasks.map(t => t.job.event_id)).toEqual(['5', '4', '3', '2', '1']);
    expect(tasks[3].parentNumber).toBe(1);
    expect(tasks[4].job.state).toBe('succeeded');
  });

  it('preserves resource identities and hides unsafe provider text', () => {
    const detail = { builds: { recursive: 'a', native: 'b' }, chunk_counts: { a: 3, b: 8 } };
    expect(resultLines(event('1', 'stage.succeeded', { detail }))).toEqual(['recursive · 3 个分块', 'native · 8 个分块']);
    expect(errorText({ error_code: 'ReadTimeout', error_message: 'Authorization: Bearer sensitive' }))
      .toBe('ReadTimeout · 原始错误信息已隐藏');
    expect(formatActor({ actor_name: '?????' })).toBe('姓名不可用');
    expect(formatActor({ actor_name: '李明' })).toBe('李明');
    expect(formatActor({ actor_type: 'deleted', actor_name: '旧姓名' })).toBe('账号已删除');
  });
});

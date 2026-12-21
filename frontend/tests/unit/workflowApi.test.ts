import { afterEach, expect, it, vi } from 'vitest';
import { formatCitations, includedText, workflows, type RunCreate } from '../../src/api/workflows';

afterEach(() => vi.unstubAllGlobals());

it('slices original chunk text by Unicode code points, preserving combining marks', () => {
  const range = { chunk_id: 'abc', start: 1, end: 5, passage_start: 33 };
  expect(includedText('A😀中e\u0301Z', range)).toBe('😀中e\u0301');
  expect(() => includedText('😀', { ...range, start: 0, end: 2 })).toThrow(RangeError);
});

it('keeps correction and system overrides separate and uses the caller idempotency key', async () => {
  const fetcher = vi.fn().mockResolvedValue(new Response('{}', { status: 202 }));
  vi.stubGlobal('fetch', fetcher);
  const body: RunCreate = { question: 'trial', overrides: { nodes: {
    correction: { prompt: null, temperature: 0 }, system: { prompt: '{{results}}', streaming: false },
  } } };
  const key = '759995c5-4394-4410-ad6b-38dbd2bbd870';
  await workflows.enqueue(body, key);
  expect(fetcher).toHaveBeenCalledWith('/api/v1/workflows/runs', expect.objectContaining({
    credentials: 'same-origin', method: 'POST', body: JSON.stringify(body),
    headers: expect.objectContaining({ 'X-CDP-CSRF': '1', 'Idempotency-Key': key }),
  }));
  expect(workflows.eventsUrl('run', 18)).toBe('/api/v1/workflows/runs/run/events?after=18');
  expect(fetcher).toHaveBeenCalledTimes(1);
});

it('formats only server-assigned positive integer references', () => {
  expect(formatCitations([1, 2])).toBe('[1][2]');
  for (const ref of [0, -1, 1.1, 2147483648]) expect(() => workflows.evidence('run', ref)).toThrow(RangeError);
});

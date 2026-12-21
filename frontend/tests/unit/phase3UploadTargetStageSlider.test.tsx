import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  TARGET_STAGE_ORDER,
  UploadTargetStageSlider,
  interpolateStageColor,
  type UploadTargetStageSliderProps,
} from '../../src/features/documents/UploadTargetStageSlider';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const roots: Root[] = [];
const hosts: HTMLDivElement[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) {
    act(() => root.unmount());
  }
  for (const host of hosts.splice(0)) host.remove();
  vi.restoreAllMocks();
});

function renderSlider(overrides: Partial<UploadTargetStageSliderProps> = {}) {
  const onChange = vi.fn();
  const onLockedAttempt = vi.fn();
  const props: UploadTargetStageSliderProps = {
    stages: TARGET_STAGE_ORDER,
    maximumOpenStage: 'UPLOAD',
    value: 'UPLOAD',
    onChange,
    onLockedAttempt,
    ...overrides,
  };
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  roots.push(root);
  hosts.push(host);
  act(() => root.render(<UploadTargetStageSlider {...props} />));
  return { host, onChange, onLockedAttempt };
}

function pointerEvent(type: string, clientX: number) {
  const event = new Event(type, { bubbles: true, cancelable: true });
  Object.defineProperties(event, {
    clientX: { value: clientX },
    pointerId: { value: 1 },
    pointerType: { value: 'mouse' },
    button: { value: 0 },
  });
  return event;
}

describe('Phase 3 continuous target-stage slider', () => {
  it('interpolates adjacent stage colors with linear RGB values', () => {
    expect(interpolateStageColor(0)).toBe('rgb(156, 232, 190)');
    expect(interpolateStageColor(0.5)).toBe('rgb(132, 226, 175)');
    expect(interpolateStageColor(1)).toBe('rgb(108, 220, 160)');
    expect(interpolateStageColor(3.5)).toBe('rgb(39, 182, 108)');
    expect(interpolateStageColor(4)).toBe('rgb(18, 158, 86)');
  });

  it('locks every stage above UPLOAD and clamps click and keyboard attempts', () => {
    const { host, onChange, onLockedAttempt } = renderSlider();
    expect(host.textContent).toContain('服务端开放上限：UPLOAD');
    expect(host.textContent).toContain('当前目标阶段：原始文件');
    expect(host.textContent).toContain('当前服务端最大开放阶段为 UPLOAD');

    const stageButtons = Array.from(host.querySelectorAll<HTMLButtonElement>('button[data-stage]'));
    expect(stageButtons).toHaveLength(5);
    expect(stageButtons.filter((button) => button.getAttribute('aria-disabled') === 'true')).toHaveLength(4);
    expect(stageButtons.some((button) => button.dataset.stage === 'VLM_CAPTION')).toBe(true);
    expect(stageButtons.some((button) => button.dataset.stage === 'EMBEDDING')).toBe(false);
    expect(stageButtons.some((button) => button.dataset.stage === 'MILVUS')).toBe(false);
    expect(host.querySelector('[data-edge="first"]')?.textContent).toBe('原始文件');
    expect(host.querySelector('[data-edge="last"]')?.textContent).toBe('向量索引');
    const labelGrid = host.querySelector('[data-edge="first"]')?.parentElement;
    expect(labelGrid?.style.overflow).not.toBe('hidden');

    act(() => host.querySelector<HTMLButtonElement>('button[data-stage="MARKDOWN"]')?.click());
    expect(onChange).toHaveBeenLastCalledWith('UPLOAD');
    expect(onLockedAttempt).toHaveBeenCalledTimes(1);
    expect(onLockedAttempt.mock.calls[0][0]).toContain('服务端开放上限为 UPLOAD');

    const handle = host.querySelector<HTMLElement>('[role="slider"]')!;
    act(() => {
      handle.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    });
    expect(onChange).toHaveBeenLastCalledWith('UPLOAD');
    expect(onLockedAttempt).toHaveBeenCalledTimes(2);
  });

  it('supports an intermediate server maximum and an all-open configuration', () => {
    const intermediate = renderSlider({
      maximumOpenStage: 'CHUNK',
      value: 'CHUNK',
    });
    const intermediateButtons = Array.from(
      intermediate.host.querySelectorAll<HTMLButtonElement>('button[data-stage]'),
    );
    expect(intermediateButtons.filter((button) => button.getAttribute('aria-disabled') === 'true')).toHaveLength(1);
    expect(intermediateButtons.find((button) => button.dataset.stage === 'PUBLISHED')
      ?.getAttribute('aria-disabled')).toBe('true');

    act(() => intermediate.host.querySelector<HTMLButtonElement>('button[data-stage="MARKDOWN"]')?.click());
    expect(intermediate.onChange).toHaveBeenLastCalledWith('MARKDOWN');
    act(() => intermediate.host.querySelector<HTMLButtonElement>('button[data-stage="PUBLISHED"]')?.click());
    expect(intermediate.onChange).toHaveBeenLastCalledWith('CHUNK');
    expect(intermediate.onLockedAttempt).toHaveBeenCalledTimes(1);

    const allOpen = renderSlider({
      maximumOpenStage: 'PUBLISHED',
      value: 'UPLOAD',
    });
    expect(Array.from(allOpen.host.querySelectorAll('button[data-stage]'))
      .some((button) => button.getAttribute('aria-disabled') === 'true')).toBe(false);
    act(() => allOpen.host.querySelector<HTMLButtonElement>('button[data-stage="PUBLISHED"]')?.click());
    expect(allOpen.onChange).toHaveBeenLastCalledWith('PUBLISHED');
    expect(allOpen.onLockedAttempt).not.toHaveBeenCalled();
  });

  it('keeps fill, handle border, and status dot in sync while dragging, then snaps', () => {
    const { host, onChange, onLockedAttempt } = renderSlider({
      maximumOpenStage: 'PUBLISHED',
      value: 'UPLOAD',
    });
    const track = host.querySelector<HTMLElement>('[data-testid="target-stage-track"]')!;
    Object.defineProperty(track, 'getBoundingClientRect', {
      configurable: true,
      value: () => ({
        x: 0,
        y: 0,
        left: 0,
        top: 0,
        right: 100,
        bottom: 44,
        width: 100,
        height: 44,
        toJSON: () => ({}),
      }),
    });

    act(() => {
      track.dispatchEvent(pointerEvent('pointerdown', 23));
      track.dispatchEvent(pointerEvent('pointermove', 23));
    });
    const fill = host.querySelector<HTMLElement>('[data-testid="target-stage-fill"]')!;
    const handle = host.querySelector<HTMLElement>('[data-testid="target-stage-handle"]')!;
    const dot = host.querySelector<HTMLElement>('[data-testid="target-stage-status-dot"]')!;
    expect(fill.dataset.color).toBe('rgb(132, 226, 175)');
    expect(handle.dataset.color).toBe(fill.dataset.color);
    expect(dot.dataset.color).toBe(fill.dataset.color);

    act(() => {
      track.dispatchEvent(pointerEvent('pointerup', 23));
    });
    expect(onChange).toHaveBeenLastCalledWith('MARKDOWN');
    expect(onLockedAttempt).not.toHaveBeenCalled();
  });

  it('clamps dragging into a locked segment to the server maximum with one toast', () => {
    const { host, onChange, onLockedAttempt } = renderSlider({
      maximumOpenStage: 'CHUNK',
      value: 'CHUNK',
    });
    const track = host.querySelector<HTMLElement>('[data-testid="target-stage-track"]')!;
    Object.defineProperty(track, 'getBoundingClientRect', {
      configurable: true,
      value: () => ({
        x: 0,
        y: 0,
        left: 0,
        top: 0,
        right: 100,
        bottom: 44,
        width: 100,
        height: 44,
        toJSON: () => ({}),
      }),
    });

    act(() => {
      track.dispatchEvent(pointerEvent('pointerdown', 65));
      track.dispatchEvent(pointerEvent('pointermove', 80));
      track.dispatchEvent(pointerEvent('pointerup', 80));
    });
    expect(onChange).toHaveBeenLastCalledWith('CHUNK');
    expect(onLockedAttempt).toHaveBeenCalledTimes(1);
    expect(onLockedAttempt.mock.calls[0][0]).toContain('CHUNK');
    expect(host.textContent).not.toContain('调试');
  });
});

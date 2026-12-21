import {
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { Box, Stack, Typography } from '@mui/material';
import type { TargetStage } from '../../api/documentManagement';
import { Icon } from '../../components/ui';

export const TARGET_STAGE_ORDER: readonly TargetStage[] = [
  'UPLOAD',
  'MARKDOWN',
  'VLM_CAPTION',
  'CHUNK',
  'PUBLISHED',
];

const STAGE_META: Record<TargetStage, { label: string; rgb: readonly [number, number, number] }> = {
  UPLOAD: { label: '原始文件', rgb: [156, 232, 190] },
  MARKDOWN: { label: 'Markdown', rgb: [108, 220, 160] },
  VLM_CAPTION: { label: '图片分析', rgb: [82, 213, 145] },
  CHUNK: { label: 'Chunk', rgb: [59, 206, 130] },
  EMBEDDING: { label: 'Embedding', rgb: [29, 185, 105] },
  MILVUS: { label: 'Milvus', rgb: [18, 158, 86] },
  PUBLISHED: { label: '向量索引', rgb: [18, 158, 86] },
};

const TRACK_INSET = 14;

function clamp(value: number, minimum: number, maximum: number) {
  return Math.min(maximum, Math.max(minimum, value));
}

export function stageDisplayName(
  stage: TargetStage,
  labels?: Partial<Record<TargetStage, string>>,
) {
  return labels?.[stage] ?? STAGE_META[stage].label;
}

export function interpolateStageColor(
  position: number,
  stages: readonly TargetStage[] = TARGET_STAGE_ORDER,
) {
  const ordered = stages.length ? stages : TARGET_STAGE_ORDER;
  const bounded = clamp(position, 0, Math.max(0, ordered.length - 1));
  const lowerIndex = Math.floor(bounded);
  const upperIndex = Math.min(ordered.length - 1, Math.ceil(bounded));
  const lower = STAGE_META[ordered[lowerIndex] ?? 'UPLOAD'].rgb;
  const upper = STAGE_META[ordered[upperIndex] ?? 'UPLOAD'].rgb;
  const progress = bounded - lowerIndex;
  const channels = lower.map((channel, index) =>
    Math.round(channel + (upper[index] - channel) * progress));
  return `rgb(${channels[0]}, ${channels[1]}, ${channels[2]})`;
}

export interface UploadTargetStageSliderProps {
  stages: readonly TargetStage[];
  maximumOpenStage: TargetStage;
  minimumStage?: TargetStage;
  value: TargetStage;
  onChange: (stage: TargetStage) => void;
  onLockedAttempt: (message: string) => void;
  stageLabels?: Partial<Record<TargetStage, string>>;
}

export function UploadTargetStageSlider({
  stages,
  maximumOpenStage,
  minimumStage,
  value,
  onChange,
  onLockedAttempt,
  stageLabels,
}: UploadTargetStageSliderProps) {
  const stageList = useMemo(() => {
    const valid = stages.filter((stage) => TARGET_STAGE_ORDER.includes(stage));
    return valid.length ? valid : [...TARGET_STAGE_ORDER];
  }, [stages]);
  const lastIndex = Math.max(0, stageList.length - 1);
  const serverMaxIndex = stageList.indexOf(maximumOpenStage);
  const maxIndex = serverMaxIndex >= 0 ? serverMaxIndex : 0;
  const rawMinIndex = minimumStage ? stageList.indexOf(minimumStage) : 0;
  const minIndex = clamp(rawMinIndex >= 0 ? rawMinIndex : 0, 0, maxIndex);
  const configuredValueIndex = stageList.indexOf(value);
  const valueIndex = clamp(configuredValueIndex >= 0 ? configuredValueIndex : minIndex, minIndex, maxIndex);
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const handleRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);
  const dragPositionRef = useRef(valueIndex);
  const lockNotifiedRef = useRef(false);
  const displayPosition = clamp(dragIndex ?? valueIndex, minIndex, maxIndex);
  const displayColor = interpolateStageColor(displayPosition, stageList);
  const nearestIndex = clamp(Math.round(displayPosition), minIndex, maxIndex);
  const currentStage = stageList[nearestIndex] ?? stageList[minIndex];
  const positionPercent = lastIndex ? displayPosition / lastIndex * 100 : 0;
  const lockedStartPercent = lastIndex ? maxIndex / lastIndex * 100 : 100;

  const notifyLocked = () => {
    const maximumLabel = stageLabels?.[maximumOpenStage] ?? maximumOpenStage;
    onLockedAttempt(`服务端开放上限为 ${maximumLabel}，已保持在允许范围内的最后阶段。`);
  };

  const pointerPosition = (clientX: number) => {
    const track = trackRef.current;
    if (!track) return null;
    const rect = track.getBoundingClientRect();
    const usableWidth = Math.max(1, rect.width - TRACK_INSET * 2);
    const ratio = clamp((clientX - rect.left - TRACK_INSET) / usableWidth, 0, 1);
    return ratio * lastIndex;
  };

  const applyPointerPosition = (rawIndex: number) => {
    const bounded = clamp(rawIndex, minIndex, lastIndex);
    if (bounded > maxIndex && !lockNotifiedRef.current) {
      lockNotifiedRef.current = true;
      notifyLocked();
    }
    dragPositionRef.current = bounded;
    setDragIndex(clamp(bounded, minIndex, maxIndex));
  };

  const finishPointer = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    const snapped = clamp(Math.round(dragPositionRef.current), minIndex, maxIndex);
    setDragIndex(null);
    const stage = stageList[snapped];
    if (stage) onChange(stage);
  };

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    const position = pointerPosition(event.clientX);
    if (position === null) return;
    event.preventDefault();
    draggingRef.current = true;
    lockNotifiedRef.current = false;
    handleRef.current?.focus();
    applyPointerPosition(position);
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture is unavailable in some test and embedded environments.
    }
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    const position = pointerPosition(event.clientX);
    if (position !== null) applyPointerPosition(position);
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    try {
      event.currentTarget.releasePointerCapture(event.pointerId);
    } catch {
      // Ignore release failures when capture was never granted.
    }
    finishPointer();
  };

  const selectStage = (index: number) => {
    if (index < minIndex) return;
    if (index > maxIndex) {
      notifyLocked();
      onChange(stageList[maxIndex]);
      return;
    }
    onChange(stageList[index]);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    let nextIndex = valueIndex;
    if (event.key === 'ArrowLeft') nextIndex = Math.max(minIndex, valueIndex - 1);
    else if (event.key === 'ArrowRight') {
      if (valueIndex >= maxIndex) {
        notifyLocked();
      } else {
        nextIndex = Math.min(maxIndex, valueIndex + 1);
      }
    } else if (event.key === 'Home') nextIndex = minIndex;
    else if (event.key === 'End') nextIndex = maxIndex;
    else return;
    event.preventDefault();
    event.stopPropagation();
    if (nextIndex !== valueIndex || event.key === 'Home' || event.key === 'End') {
      const stage = stageList[nextIndex];
      if (stage) onChange(stage);
    }
  };

  return (
    <Box data-testid="target-stage-slider">
      <Stack
        direction={{ xs: 'column', sm: 'row' }}
        alignItems={{ xs: 'flex-start', sm: 'center' }}
        justifyContent="space-between"
        gap={1}
        mb={1}
      >
        <Typography variant="body2" color="text.secondary">
          服务端开放上限：
          <Box component="span" sx={{ color: 'text.primary', fontWeight: 750, fontFamily: 'monospace' }}>
            {stageLabels?.[maximumOpenStage] ?? maximumOpenStage}
          </Box>
        </Typography>
        <Stack
          data-testid="target-stage-status"
          direction="row"
          alignItems="center"
          gap={0.75}
          sx={{
            px: 1.15,
            py: 0.45,
            border: '1px solid #E2E8F0',
            borderRadius: 99,
            bgcolor: '#FFFFFF',
          }}
        >
          <Box
            data-testid="target-stage-status-dot"
            data-color={displayColor}
            aria-hidden
            sx={{ width: 8, height: 8, borderRadius: '50%', bgcolor: displayColor, flexShrink: 0 }}
          />
          <Typography variant="caption" fontWeight={700} color="text.primary" noWrap>
            当前目标阶段：{stageDisplayName(currentStage, stageLabels)}
          </Typography>
        </Stack>
      </Stack>

      <Box
        ref={trackRef}
        data-testid="target-stage-track"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={finishPointer}
        sx={{
          position: 'relative',
          height: 44,
          borderRadius: '14px',
          bgcolor: '#F1F5F9',
          cursor: 'pointer',
          touchAction: 'none',
          userSelect: 'none',
          overflow: 'visible',
        }}
      >
        <Box
          sx={{
            position: 'absolute',
            left: `${TRACK_INSET}px`,
            right: `${TRACK_INSET}px`,
            top: '50%',
            height: 6,
            borderRadius: 99,
            bgcolor: '#E2E8F0',
            transform: 'translateY(-50%)',
            overflow: 'hidden',
          }}
        >
          <Box
            data-testid="target-stage-fill"
            data-color={displayColor}
            sx={{
              position: 'absolute',
              inset: 0,
              right: 'auto',
              width: `${positionPercent}%`,
              bgcolor: displayColor,
              transition: dragIndex === null ? 'width 160ms ease, background-color 160ms ease' : 'none',
            }}
          />
          <Box
            data-testid="target-stage-locked"
            aria-hidden
            sx={{
              position: 'absolute',
              top: 0,
              bottom: 0,
              left: `${lockedStartPercent}%`,
              right: 0,
              background:
                'repeating-linear-gradient(135deg, rgba(148,163,184,.40) 0 5px, rgba(226,232,240,.58) 5px 10px)',
            }}
          />
        </Box>

        <Box
          sx={{
            position: 'absolute',
            left: `${TRACK_INSET}px`,
            right: `${TRACK_INSET}px`,
            top: 0,
            bottom: 0,
            pointerEvents: 'none',
          }}
        >
          <Box
            ref={handleRef}
            data-testid="target-stage-handle"
            data-color={displayColor}
            role="slider"
            tabIndex={0}
            aria-label="处理目标阶段"
            aria-valuemin={0}
            aria-valuemax={maxIndex}
            aria-valuenow={valueIndex}
            aria-valuetext={`${stageDisplayName(stageList[valueIndex], stageLabels)}（${stageList[valueIndex]}）`}
            onKeyDown={handleKeyDown}
            sx={{
              position: 'absolute',
              left: `${positionPercent}%`,
              top: '50%',
              width: 20,
              height: 20,
              borderRadius: '50%',
              bgcolor: '#FFFFFF',
              border: '3px solid',
              borderColor: displayColor,
              boxShadow: '0 2px 8px rgba(15, 23, 42, 0.18)',
              transform: 'translate(-50%, -50%)',
              transition: dragIndex === null ? 'left 160ms ease, border-color 160ms ease' : 'none',
              cursor: 'grab',
              pointerEvents: 'auto',
              outline: 'none',
              '&:focus-visible': {
                boxShadow: '0 0 0 4px rgba(77, 70, 200, 0.22), 0 2px 8px rgba(15, 23, 42, 0.18)',
              },
            }}
          />
        </Box>
      </Box>

      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: `repeat(${stageList.length}, minmax(0, 1fr))`,
          alignItems: 'start',
          mt: 0.75,
          mx: { xs: -0.5, sm: 0 },
          overflow: 'visible',
        }}
      >
        {stageList.map((stage, index) => {
          const locked = index > maxIndex;
          const selected = index === valueIndex;
          const align = index === 0 ? 'flex-start' : index === stageList.length - 1 ? 'flex-end' : 'center';
          return (
            <Box
              component="button"
              type="button"
              key={stage}
              data-stage={stage}
              data-edge={index === 0 ? 'first' : index === stageList.length - 1 ? 'last' : undefined}
              data-color={index === valueIndex ? displayColor : undefined}
              aria-disabled={locked || undefined}
              aria-pressed={selected}
              aria-label={`${stageDisplayName(stage, stageLabels)}（${stage}）${locked ? '，已锁定' : ''}`}
              onClick={() => selectStage(index)}
              sx={{
                appearance: 'none',
                border: 0,
                bgcolor: 'transparent',
                p: 0.25,
                m: 0,
                minWidth: 0,
                display: 'flex',
                alignItems: 'center',
                justifyContent: align,
                gap: '2px',
                color: locked ? '#94A3B8' : selected ? '#0F172A' : '#475569',
                font: 'inherit',
                fontSize: { xs: '8.5px', sm: '12px' },
                lineHeight: 1.35,
                fontWeight: selected ? 750 : 600,
                whiteSpace: 'nowrap',
                cursor: locked ? 'not-allowed' : 'pointer',
                overflow: 'visible',
                '&:focus-visible': {
                  outline: '2px solid #4D46C8',
                  outlineOffset: 2,
                  borderRadius: '4px',
                },
              }}
            >
              <Box component="span" sx={{ overflow: 'visible' }}>{stageDisplayName(stage, stageLabels)}</Box>
              {locked && <Icon name="lock" size={10} />}
            </Box>
          );
        })}
      </Box>

      <Typography
        variant="caption"
        color="text.secondary"
        component="p"
        sx={{ mt: 1.25, mb: 0, lineHeight: 1.65 }}
      >
        阶段声明与实际执行分离。当前服务端最大开放阶段为 {stageLabels?.[maximumOpenStage] ?? maximumOpenStage}，选择目标阶段不会自动启动后台任务。
      </Typography>
    </Box>
  );
}

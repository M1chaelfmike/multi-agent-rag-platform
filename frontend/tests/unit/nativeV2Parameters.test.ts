import { describe, expect, it } from 'vitest';
import type { Values } from '../../src/api/chunking';
import { builtins, invalid } from '../../src/components/ChunkParameters';

const fields = {
  min_tokens: { default: 120, minimum: 0, maximum: 4096 },
  target_tokens: { default: 768, minimum: 32, maximum: 8192 },
  max_tokens: { default: 1536, minimum: 32, maximum: 16384 },
  overlap_tokens: { default: 32, minimum: 0, maximum: 8191 },
};

describe('Native V2 切分约束', () => {
  const values = builtins(fields);

  it('允许相等的长度边界，强制窗口可不重叠', () => {
    expect(invalid(fields, values)).toBe(false);
    expect(invalid(fields, { ...values, min_tokens: 768, max_tokens: 768, overlap_tokens: 0 })).toBe(false);
  });

  it.each<Values>([
    { min_tokens: 769 }, { max_tokens: 767 }, { overlap_tokens: 768 },
    { target_tokens: 32, min_tokens: 32 }, { target_tokens: NaN }, { max_tokens: 1536.5 },
  ])('拒绝无效参数 %o', (params) => {
    expect(invalid(fields, { ...values, ...params })).toBe(true);
  });

  it('字符版参数沿用原有字段约束', () => {
    const legacy = { max_chars: { minimum: 100, maximum: 4000, default: 1600 } };
    expect(invalid(legacy, builtins(legacy))).toBe(false);
    expect(invalid(legacy, { max_chars: 99 })).toBe(true);
  });
});

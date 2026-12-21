import { describe, expect, it } from 'vitest';
import { markdownFragment } from '../../src/components/MarkdownPreview';

const path = '/api/v1/assets/documents/' + 'a'.repeat(32) + '/' + 'b'.repeat(32) + '/images/' + 'c'.repeat(64) + '.png';

describe('Markdown preview', () => {
  it('preserves captions, controlled images and scrollable tables', () => {
    const fragment = markdownFragment([
      '# Title', '', '![Figure](http://former-host.example' + path + ')', '',
      '> **图片解读（AI 生成，待核验）：** description', '', '| A | B |', '| --- | --- |', '| C | D |',
    ].join('\n'));
    expect(fragment.querySelector('h1')?.textContent).toBe('Title');
    expect(fragment.querySelector('img')?.getAttribute('src')).toBe(path);
    expect(fragment.querySelector('.table-wrap table')).toBeTruthy();
    expect(fragment.textContent).toContain('待核验');
  });
  it('strips scripts, active links, handler attributes and arbitrary image sources', () => {
    const fragment = markdownFragment('<script>alert(1)</script>\n\n' +
      '<img alt="excluded" src="https://external.example/track" onerror="alert(2)">\n\n' +
      '<img src="' + path + '" srcset="https://external.example/track 2x" onload="alert(3)">\n\n' +
      '[outside](https://external.example) [active](javascript:alert(4))');
    expect(fragment.querySelector('script')).toBeNull();
    expect(fragment.querySelector('[onerror],[onload],[srcset]')).toBeNull();
    expect(fragment.querySelectorAll('img')).toHaveLength(1);
    expect(fragment.querySelectorAll('a[href]')).toHaveLength(1);
    expect(fragment.textContent).toContain('excluded');
  });
  it('preserves MinerU chart tables that contain blank rows', () => {
    const fragment = markdownFragment('<details>\n<summary>line</summary>\n\n| A | B |\n\n| --- | --- |\n\n| 1 | 2 |\n</details>');
    expect(fragment.querySelector('table td')?.textContent).toBe('1');
  });
});

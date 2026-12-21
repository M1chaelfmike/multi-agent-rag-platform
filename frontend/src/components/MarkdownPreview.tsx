import { useEffect, useRef, useState } from 'react';
import DOMPurify from 'dompurify';
import { Marked, type Token } from 'marked';
import { Box, Dialog, DialogContent, DialogTitle, Stack, ToggleButton, ToggleButtonGroup } from '@mui/material';
import { ActionIconButton } from './ui';

const parser = new Marked({
  gfm: true,
  extensions: [{
    name: 'chartTable',
    level: 'block',
    tokenizer(source) {
      const wrapper = /^ {0,3}<details\b[^>\n]*>[ \t\n]*<summary>[ \t]*line[ \t]*<\/summary>[ \t]*\n/i.exec(source);
      if (!wrapper) return;
      const rows = /^(?:[ \t]*\n)*(?:[ \t]{0,3}\|[^\n]*(?:\n(?:[ \t]*\n)*|$))+/.exec(source.slice(wrapper[0].length));
      if (!rows) return;
      const tokens = this.lexer.blockTokens(rows[0].split('\n').filter((row) => row.trim()).join('\n'));
      if (tokens.length === 1 && tokens[0].type === 'table') return { type: 'chartTable', raw: wrapper[0] + rows[0], tokens };
    },
    renderer(token) { return this.parser.parse(token.tokens as Token[]); },
  }],
});
const tags = ['a', 'blockquote', 'br', 'caption', 'code', 'del', 'details', 'em', 'figure', 'figcaption',
  'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'img', 'input', 'li', 'ol', 'p', 'pre', 'strong', 'sub',
  'summary', 'sup', 'table', 'tbody', 'td', 'th', 'thead', 'tfoot', 'tr', 'ul'];
const figurePath = /^\/api\/v1\/assets\/documents\/[a-f0-9]{32}\/[a-f0-9]{32}\/images\/[a-f0-9]{64}\.(?:jpeg|jpg|png|webp)$/;
const localImage = /^\/?images\/[a-f0-9]{64}\.(?:jpeg|jpg|png|webp)$/;
interface AssetScope {
  documentId: string;
  markdownId?: string;
  kbId?: string;
}

function imageUrl(path: string, scope?: AssetScope) {
  if (!scope) return figurePath.test(path) ? path : null;
  if (!scope.markdownId || (!figurePath.test(path) && !localImage.test(path))) return null;
  const query = scope.kbId ? '?kb_id=' + encodeURIComponent(scope.kbId) : '';
  return '/api/v1/v5/documents/' + encodeURIComponent(scope.documentId)
    + '/markdown-versions/' + encodeURIComponent(scope.markdownId)
    + '/images/' + path.slice(path.lastIndexOf('/') + 1) + query;
}

const sanitizer = DOMPurify();
sanitizer.addHook('uponSanitizeAttribute', (_node, data) => {
  if (data.attrName === 'href') {
    data.keepAttr = false;
  } else if (data.attrName === 'src') {
    const base = window.location.origin === 'null' ? 'http://localhost' : window.location.origin;
    const url = URL.canParse(data.attrValue, base) ? new URL(data.attrValue, base) : null;
    data.keepAttr = Boolean(url && ['http:', 'https:'].includes(url.protocol) && (figurePath.test(url.pathname) || localImage.test(url.pathname)));
    if (url && data.keepAttr) data.attrValue = url.pathname;
  }
});
export function markdownFragment(markdown: string, scope?: AssetScope) {
  const fragment = sanitizer.sanitize(parser.parse(markdown, { async: false }), {
    ALLOWED_TAGS: tags,
    ALLOWED_ATTR: ['align', 'alt', 'checked', 'colspan', 'disabled', 'href', 'rowspan', 'scope', 'src', 'start', 'title', 'type'],
    ALLOW_DATA_ATTR: false,
    ALLOW_ARIA_ATTR: false,
    RETURN_DOM_FRAGMENT: true,
  });
  for (const input of fragment.querySelectorAll('input')) {
    if (input.type === 'checkbox') input.disabled = true;
    else input.remove();
  }
  for (const image of fragment.querySelectorAll('img')) {
    const path = imageUrl(image.getAttribute('src') ?? '', scope);
    if (!path) {
      image.replaceWith(document.createTextNode(image.alt || (scope ? '图片不可用' : '')));
      continue;
    }
    const link = document.createElement('a');
    link.href = path;
    link.setAttribute('aria-label', '预览图片 ' + image.alt);
    image.loading = 'lazy';
    image.addEventListener('error', () => link.replaceWith(document.createTextNode('图片不可用 ' + image.alt)));
    image.setAttribute('src', path);
    image.replaceWith(link);
    link.append(image);
  }
  for (const table of fragment.querySelectorAll('table')) {
    const wrap = document.createElement('div');
    wrap.className = 'table-wrap';
    table.replaceWith(wrap);
    wrap.append(table);
  }
  return fragment;
}

export function MarkdownPreview({ markdown, showSource = false, scope }: {
  markdown: string; showSource?: boolean; scope?: AssetScope;
}) {
  const documentId = scope?.documentId;
  const markdownId = scope?.markdownId;
  const kbId = scope?.kbId;
  const target = useRef<HTMLDivElement>(null);
  const [source, setSource] = useState(false);
  const [image, setImage] = useState<{ url: string; alt: string } | null>(null);
  useEffect(() => {
    if (!source) target.current?.replaceChildren(markdownFragment(markdown, documentId ? { documentId, markdownId, kbId } : undefined));
  }, [markdown, source, documentId, markdownId, kbId]);
  return <Stack gap={1.5}>
    {showSource && <ToggleButtonGroup value={source ? 'source' : 'rendered'} exclusive onChange={(_, value) => { if (value) setSource(value === 'source'); }} size="small" aria-label="Markdown 显示模式">
      <ToggleButton value="rendered">渲染视图</ToggleButton><ToggleButton value="source">Markdown 原文</ToggleButton>
    </ToggleButtonGroup>}
    {source ? <Box component="pre" className="markdown-source">{markdown}</Box> :
      <Box ref={target} className="md-preview" onClick={(event) => {
        if (!(event.target instanceof Element)) return;
        const link = event.target.closest('a');
        const img = link?.querySelector('img');
        const url = link?.getAttribute('href');
        if (url && img && url === img.getAttribute('src')) {
          event.preventDefault();
          setImage({ url, alt: img.alt });
        }
      }} />}
    {image && <Dialog open onClose={() => setImage(null)} maxWidth="lg" fullWidth>
      <DialogTitle><Stack direction="row" justifyContent="space-between" alignItems="center">图片预览<ActionIconButton icon="close" label="关闭图片预览" onClick={() => setImage(null)} /></Stack></DialogTitle>
      <DialogContent><Box component="img" display="block" mx="auto" maxWidth="100%" maxHeight="72vh" src={image.url} alt={image.alt} /></DialogContent>
    </Dialog>}
  </Stack>;
}

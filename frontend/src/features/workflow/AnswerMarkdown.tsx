import { useLayoutEffect, useRef } from 'react';
import { Box } from '@mui/material';
import { markdownFragment } from '../../components/MarkdownPreview';
import type { Evidence } from './view';

function bindReferences(fragment: DocumentFragment, evidence: Evidence[]) {
  const references = new Map<string, string | null>();
  for (const { citation, id } of evidence) {
    if (!citation || !Number.isSafeInteger(citation) || citation < 1) continue;
    const label = '[' + citation + ']';
    // Ambiguous numbers must stay plain text.
    references.set(label, references.has(label) ? null : id);
  }
  if (!references.size) return;
  const walker = document.createTreeWalker(fragment, NodeFilter.SHOW_TEXT);
  const targets: Text[] = [];
  while (walker.nextNode()) {
    const node = walker.currentNode as Text;
    if (node.data.includes('[') && !node.parentElement?.closest('pre, code, a')) targets.push(node);
  }
  for (const node of targets) {
    const parts = node.data.split(/(\[[1-9]\d*\])/g);
    node.replaceWith(...parts.map(part => {
      const id = references.get(part);
      if (!id) return part;
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.evidence = id;
      button.textContent = part;
      button.setAttribute('aria-label', '查看证据 ' + part);
      return button;
    }));
  }
}

export function AnswerMarkdown({ text, evidence, onEvidence }: {
  text: string; evidence: Evidence[]; onEvidence: (id: string) => void;
}) {
  const target = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const root = target.current;
    if (!root) return;
    const fragment = markdownFragment(text);
    // Workflow answers expose evidence only. Never load document assets from model-generated paths.
    for (const image of fragment.querySelectorAll('img')) {
      (image.closest('a') ?? image).replaceWith(document.createTextNode(image.alt));
    }
    bindReferences(fragment, evidence);
    const offsets = Array.from(root.querySelectorAll('pre, .table-wrap'), element => element.scrollLeft);
    const buttons = Array.from(root.querySelectorAll('button'));
    const focused = buttons.findIndex(button => button === document.activeElement);
    root.replaceChildren(fragment);
    root.querySelectorAll('pre, .table-wrap').forEach((element, i) => {
      if (offsets[i]) element.scrollLeft = offsets[i];
    });
    if (focused >= 0) {
      const next = root.querySelectorAll('button')[focused];
      if (next?.dataset.evidence === buttons[focused].dataset.evidence) next.focus({ preventScroll: true });
    }
  }, [text, evidence]);

  return <Box ref={target} className="md-preview" onClick={event => {
    const id = event.target instanceof HTMLButtonElement && event.target.dataset.evidence;
    if (id) onEvidence(id);
  }} sx={{
    whiteSpace: 'normal', minWidth: 0, overflowWrap: 'anywhere',
    '& > *': { mt: 0 }, '& > * + *': { mt: 1.5 }, '& > :last-child': { mb: 0 },
    '& pre, & .table-wrap': { maxWidth: '100%', overflowX: 'auto' },
    '& pre': { whiteSpace: 'pre', overflowWrap: 'normal' },
    '& th, & td': { minWidth: '7em', textAlign: 'left' },
    '& :not(pre) > code': { bgcolor: '#f3f4fa', borderRadius: 0.5, px: 0.5 },
    '& button': { border: 0, borderRadius: 0.5, px: 0.5, mx: 0.25, bgcolor: 'primary.light',
      color: 'primary.dark', font: 'inherit', fontWeight: 650, cursor: 'pointer',
      '&:hover, &:focus-visible': { textDecoration: 'underline' } },
  }} />;
}
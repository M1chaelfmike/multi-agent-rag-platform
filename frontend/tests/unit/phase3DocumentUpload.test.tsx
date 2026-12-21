import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../../src/api/client';
import {
  documentManagementApi,
  type TargetStage,
  type UploadKBOption,
  type UploadOptions,
  type UploadResult,
} from '../../src/api/documentManagement';
import type { AuthSession } from '../../src/api/users';
import { UploadPage } from '../../src/features/documents/UploadPage';
import { AuthProvider, AdminRoute } from '../../src/hooks/useAuth';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const STAGES: TargetStage[] = [
  'UPLOAD',
  'MARKDOWN',
  'VLM_CAPTION',
  'CHUNK',
  'EMBEDDING',
  'MILVUS',
  'PUBLISHED',
];

const publicOrdinary: UploadKBOption = {
  kb_id: 'kb-public',
  name: '公共研发库',
  visibility: 'public',
  confidential: false,
};
const ownPrivate: UploadKBOption = {
  kb_id: 'kb-private',
  name: '我的私有库',
  visibility: 'private',
  confidential: false,
};
const confidentialKb: UploadKBOption = {
  kb_id: 'kb-secret',
  name: '保密核心库',
  visibility: 'private',
  confidential: true,
};

const qualifiedAdmin: AuthSession = {
  principal_id: 'admin-qualified',
  employee_id: 'A1001',
  name: '保密管理员',
  role: 'ADMIN',
  can_view_confidential: true,
};
const plainAdmin: AuthSession = {
  principal_id: 'admin-qualified',
  employee_id: 'A1001',
  name: '普通管理员',
  role: 'ADMIN',
  can_view_confidential: false,
};
const superAdmin: AuthSession = {
  principal_id: 'super-admin',
  employee_id: 'SA000001',
  name: '超级管理员',
  role: 'SUPER_ADMIN',
  // The UI must still grant SUPER_ADMIN the natural qualification.
  can_view_confidential: false,
};
const ordinaryUser: AuthSession = {
  principal_id: 'user-1',
  employee_id: 'U1001',
  name: '普通用户',
  role: 'USER',
  can_view_confidential: false,
};

const roots: Root[] = [];
const hosts: HTMLDivElement[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) {
    act(() => root.unmount());
  }
  for (const host of hosts.splice(0)) host.remove();
  document.body.replaceChildren();
  vi.restoreAllMocks();
});

const flush = () => act(async () => {
  await new Promise((resolve) => setTimeout(resolve, 15));
});

async function waitFor(predicate: () => boolean, rounds = 120) {
  for (let index = 0; index < rounds; index += 1) {
    if (predicate()) return;
    await flush();
  }
  throw new Error('condition was not reached');
}

function uploadOptions(overrides: Partial<UploadOptions> = {}): UploadOptions {
  return {
    knowledge_bases: [publicOrdinary, ownPrivate],
    can_confidential: true,
    maximum_open_stage: 'UPLOAD',
    stages: [...STAGES],
    ...overrides,
  };
}

function testFile(name: string, size = 1024): File {
  const file = new File(['x'], name, {
    type: name.toLowerCase().endsWith('.md') ? 'text/markdown' : 'application/pdf',
    lastModified: 1,
  });
  Object.defineProperty(file, 'size', { configurable: true, value: size });
  return file;
}

function buttonByText(text: string, root: ParentNode = document.body) {
  return Array.from(root.querySelectorAll<HTMLButtonElement>('button')).find(
    (button) => button.textContent?.trim() === text,
  );
}

function dialogElement() {
  return document.body.querySelector<HTMLElement>('[role="dialog"]');
}

const KB_NAME_BY_ID: Record<string, string> = {
  'kb-public': '公共研发库',
  'kb-private': '我的私有库',
  'kb-secret': '保密核心库',
};

function kbCheckbox(host: HTMLElement, kbIdOrName: string) {
  const displayName = KB_NAME_BY_ID[kbIdOrName] ?? kbIdOrName;
  const label = Array.from(host.querySelectorAll('label')).find(
    (candidate) => candidate.textContent?.includes(displayName),
  );
  return label?.querySelector<HTMLInputElement>('input[type="checkbox"]') ?? null;
}

function selectFiles(host: HTMLElement, files: File[]) {
  const input = host.querySelector<HTMLInputElement>('input[type="file"]');
  if (!input) throw new Error('file input was not rendered');
  Object.defineProperty(input, 'files', { configurable: true, value: files });
  act(() => {
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

function successResult(
  file: File,
  config: { kbIds: string[]; confidential: boolean; targetStage: TargetStage },
): UploadResult {
  return {
    document_id: `doc-${file.name}`,
    source_version_id: `src-${file.name}`,
    confidential: config.confidential,
    target_stage: config.targetStage,
    upload_state: 'uploaded',
    upload_status: '原始文件已上传，等待后续处理',
    kb_ids: config.kbIds,
  };
}

interface RenderUploadOptions {
  user?: AuthSession;
  options?: UploadOptions;
  entry?: string;
  withAdminRoute?: boolean;
}

async function renderUpload({
  user = qualifiedAdmin,
  options = uploadOptions(),
  entry = '/documents/upload?kb=kb-public',
  withAdminRoute = false,
}: RenderUploadOptions = {}) {
  const optionsSpy = vi.spyOn(documentManagementApi, 'uploadOptions')
    .mockResolvedValue(options);
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  roots.push(root);
  hosts.push(host);

  const tree = (renderUser: AuthSession) => (
    <AuthProvider user={renderUser}>
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[entry]}>
          <Routes>
            <Route
              path="/documents/upload"
              element={withAdminRoute
                ? <AdminRoute><UploadPage /></AdminRoute>
                : <UploadPage />}
            />
            <Route path="/knowledge-bases" element={<div data-testid="landing">知识库列表入口</div>} />
            <Route path="/" element={<div data-testid="landing">返回首页</div>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>
    </AuthProvider>
  );

  await act(async () => {
    root.render(tree(user));
  });
  return {
    host,
    root,
    client,
    optionsSpy,
    async rerender(nextUser: AuthSession) {
      await act(async () => {
        root.render(tree(nextUser));
      });
    },
  };
}

describe('Phase 3 upload-only UI', () => {
  it('grants SUPER_ADMIN both confidentiality choices with no default and all legal KBs', async () => {
    const { host } = await renderUpload({
      user: superAdmin,
      options: uploadOptions({
        knowledge_bases: [publicOrdinary, confidentialKb],
      }),
      entry: '/documents/upload',
    });
    await waitFor(() => host.textContent?.includes('选择目标知识库') ?? false);
    const ordinary = host.querySelector<HTMLInputElement>('input[value="ORDINARY"]');
    const confidential = host.querySelector<HTMLInputElement>('input[value="CONFIDENTIAL"]');
    expect(ordinary?.checked).toBe(false);
    expect(confidential?.checked).toBe(false);
    expect(host.textContent).toContain('保密核心库');
    expect(host.textContent).not.toContain('kb-public');
    expect(host.textContent).not.toContain('kb-secret');
    act(() => confidential?.click());
    expect(confidential?.checked).toBe(true);

    const first = kbCheckbox(host, 'kb-public');
    const second = kbCheckbox(host, 'kb-secret');
    expect(first?.checked).toBe(false);
    expect(second?.checked).toBe(false);
    act(() => first?.click());
    act(() => second?.click());
    expect(host.textContent).toContain('已选 2 个');
  });

  it('limits ADMIN choices to the authorized upload-options response', async () => {
    const { host } = await renderUpload({
      user: qualifiedAdmin,
      options: uploadOptions({ knowledge_bases: [publicOrdinary, ownPrivate] }),
    });
    await waitFor(() => host.textContent?.includes('我的私有库') ?? false);
    expect(host.textContent).not.toContain('kb-other-admin-private');
    expect(host.textContent).not.toContain('kb-private');
    expect(kbCheckbox(host, 'kb-public')?.checked).toBe(true);
    act(() => kbCheckbox(host, 'kb-private')?.click());
    expect(host.textContent).toContain('已选 2 个');
    expect(host.querySelector('input[value="CONFIDENTIAL"]')).not.toBeNull();
  });

  it('auto-locks Ordinary, filters confidential KBs, and cleans stale IDs before submit', async () => {
    const options = uploadOptions({
      knowledge_bases: [publicOrdinary, confidentialKb],
    });
    const rendered = await renderUpload({ user: qualifiedAdmin, options });
    await waitFor(() => rendered.host.textContent?.includes('保密核心库') ?? false);
    act(() => kbCheckbox(rendered.host, 'kb-secret')?.click());
    expect(rendered.host.textContent).toContain('已选 2 个');

    await rendered.rerender(plainAdmin);
    await waitFor(() => rendered.host.textContent?.includes('已自动锁定为普通级别') ?? false);
    expect(rendered.host.textContent).not.toContain('保密核心库');
    expect(rendered.host.textContent).not.toContain('kb-secret');
    expect(rendered.host.querySelector('input[value="CONFIDENTIAL"]')).toBeNull();
    expect(rendered.host.textContent).toContain('已选 1 个');

    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => successResult(file, config),
    );
    const file = testFile('plain.pdf');
    selectFiles(rendered.host, [file]);
    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    expect(dialogElement()?.textContent).toContain('Ordinary（普通）');
    expect(dialogElement()?.textContent).not.toContain('Confidential');
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    await waitFor(() => document.body.textContent?.includes('原始文件已上传，Document 已登记') ?? false);
    expect(upload).toHaveBeenCalledTimes(1);
    expect(upload.mock.calls[0][0]).toBe(file);
    expect(upload.mock.calls[0][1]).toEqual({
      kbIds: ['kb-public'],
      confidential: false,
      targetStage: 'UPLOAD',
    });
  });

  it('blocks USER from directly entering the upload route', async () => {
    const userPage = await renderUpload({
      user: ordinaryUser,
      entry: '/documents/upload?kb=kb-public',
      withAdminRoute: true,
    });
    await waitFor(() => userPage.host.textContent?.includes('返回首页') ?? false);
    expect(userPage.optionsSpy).not.toHaveBeenCalled();
  });

  it('allows ADMIN without KB context and loads manageable knowledge bases', async () => {
    const adminWithoutContext = await renderUpload({
      user: qualifiedAdmin,
      entry: '/documents/upload',
      withAdminRoute: true,
    });
    await waitFor(() => adminWithoutContext.host.textContent?.includes('选择原始文件') ?? false);
    expect(adminWithoutContext.optionsSpy).toHaveBeenCalledTimes(1);
    expect(adminWithoutContext.host.textContent).toContain('公共研发库');
    expect(adminWithoutContext.host.textContent).toContain('我的私有库');
    expect(adminWithoutContext.host.textContent).not.toContain('kb-public');
    expect(adminWithoutContext.host.textContent).not.toContain('kb-private');
    expect(adminWithoutContext.host.textContent).toContain('已选 0 个');
    expect(adminWithoutContext.host.textContent).not.toContain('已清除该 KB 上下文');
  });

  it('clears an unauthorized ADMIN KB context and shows a recoverable warning', async () => {
    const { host } = await renderUpload({
      user: qualifiedAdmin,
      entry: '/documents/upload?kb=kb-unauthorized',
    });
    await waitFor(() => host.textContent?.includes('已清除该 KB 上下文') ?? false);
    expect(host.textContent).toContain('当前知识库不在你的有效授权范围内');
    expect(host.textContent).not.toContain('kb-unauthorized');
    expect(host.textContent).toContain('已选 0 个');
    act(() => kbCheckbox(host, 'kb-public')?.click());
    expect(host.textContent).toContain('已选 1 个');
  });

  it('shows a clear empty state when ADMIN has no manageable KBs', async () => {
    const { host } = await renderUpload({
      user: plainAdmin,
      entry: '/documents/upload',
      options: uploadOptions({
        knowledge_bases: [],
        can_confidential: false,
      }),
    });
    await waitFor(() => host.textContent?.includes('没有可管理的目标知识库') ?? false);
    expect(host.textContent).toContain('上传原始文件');
    expect(host.textContent).toContain('已自动锁定为普通级别');
  });

  it('supports single and multiple PDF/MD selection, skip feedback, removal, clear, and long-name Tooltip', async () => {
    const { host } = await renderUpload();
    await waitFor(() => host.textContent?.includes('选择原始文件') ?? false);
    const longName = '这是一份用于验证超长文件名不会破坏布局并且可以通过提示查看完整名称的原始文件.pdf';
    const pdf = testFile(longName, 1024 * 1024);
    const markdown = testFile('notes.md', 512 * 1024);
    const unsupported = testFile('image.png', 1024);

    selectFiles(host, [pdf]);
    expect(host.textContent).toContain('已选择 1 个文件（共 1.00 MB）');
    selectFiles(host, [markdown, unsupported]);
    await waitFor(() => host.textContent?.includes('已选择 2 个文件（共 1.50 MB）') ?? false);
    expect(document.body.textContent).toContain('已跳过不支持的文件');
    expect(document.body.textContent).toContain('仅支持 PDF / MD');

    const nameNode = Array.from(host.querySelectorAll('p')).find(
      (node) => node.textContent === longName,
    );
    expect(nameNode).toBeTruthy();
    act(() => {
      nameNode?.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
    });
    await waitFor(() =>
      Array.from(document.body.querySelectorAll('[role="tooltip"]'))
        .some((tip) => tip.textContent === longName));

    act(() => host.querySelector<HTMLButtonElement>(`button[aria-label="移除文件 ${longName}"]`)?.click());
    expect(host.textContent).toContain('已选择 1 个文件（共 0.50 MB）');
    act(() => buttonByText('清空全部', host)?.click());
    expect(host.textContent).not.toContain('已选择 1 个文件');
    expect(host.textContent).toContain('尚未选择文件');
  });

  it('uses the confirmation modal, serializes calls, shows real progress, and locks closing while uploading', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('unexpected fetch'));
    const { host } = await renderUpload();
    await waitFor(() => host.textContent?.includes('选择原始文件') ?? false);
    const files = [testFile('a.pdf', 1024 * 1024), testFile('b.md', 1024 * 1024)];
    selectFiles(host, files);
    act(() => host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.click());

    let active = 0;
    let maxActive = 0;
    const order: string[] = [];
    let releaseFirst: (() => void) | null = null;
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    let reportFirstProgress: ((value: number) => void) | null = null;
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config, onProgress) => {
        active += 1;
        maxActive = Math.max(maxActive, active);
        order.push(file.name);
        if (file.name === 'a.pdf') reportFirstProgress = onProgress;
        onProgress(40);
        if (file.name === 'a.pdf') await firstGate;
        active -= 1;
        return successResult(file, config);
      },
    );

    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    expect(upload).not.toHaveBeenCalled();
    expect(dialogElement()?.textContent).toContain('入库配置确认');
    expect(dialogElement()?.textContent).toContain('共 2.00 MB');
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    await waitFor(() => dialogElement()?.textContent?.includes('正在上传原始文件') ?? false);
    await waitFor(() => dialogElement()?.textContent?.includes('真实总体传输进度：20%') ?? false);
    expect(dialogElement()?.textContent).toContain('文件传输中：40%');
    expect(upload).toHaveBeenCalledTimes(1);

    act(() => {
      reportFirstProgress?.(100);
    });
    await waitFor(() => dialogElement()?.textContent?.includes('服务端保存中') ?? false);
    expect(dialogElement()?.textContent).toContain(
      '文件已传输 100%，服务端正在保存至对象存储并关联知识库，请等待确认…',
    );

    expect(document.querySelector('[aria-label="关闭上传窗口"]')).toBeNull();
    const dialog = dialogElement()!;
    act(() => {
      dialog.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
      const backdrop = document.body.querySelector<HTMLElement>('.MuiBackdrop-root');
      backdrop?.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
      backdrop?.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    });
    await flush();
    expect(dialogElement()).toBeTruthy();

    await act(async () => {
      releaseFirst?.();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => document.body.textContent?.includes('上传结果') ?? false);
    expect(order).toEqual(['a.pdf', 'b.md']);
    expect(maxActive).toBe(1);
    expect(upload).toHaveBeenCalledTimes(2);
    expect(dialogElement()?.textContent).toContain('原始文件已上传，Document 已登记，等待后续处理');
    expect(dialogElement()?.textContent).not.toContain('已发布');
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('handles partial success, retries only FAILED items, and leaves UNKNOWN for manual verification', async () => {
    const { host } = await renderUpload();
    await waitFor(() => host.textContent?.includes('选择原始文件') ?? false);
    selectFiles(host, [testFile('ok.pdf'), testFile('bad.md'), testFile('timeout.pdf')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.click());
    const attempts = new Map<string, number>();
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => {
        attempts.set(file.name, (attempts.get(file.name) ?? 0) + 1);
        if (file.name === 'bad.md' && attempts.get(file.name) === 1) {
          throw new Error('服务端拒绝：文件内容校验失败。');
        }
        if (file.name === 'timeout.pdf') {
          throw Object.assign(
            new Error('上传响应超时，服务端结果不明确。请先人工核验该文件是否已入库，不要直接重试。'),
            { outcomeUnknown: true },
          );
        }
        return successResult(file, config);
      },
    );

    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => dialogElement()?.textContent?.includes('有 1 个文件状态不明') ?? false);
    expect(dialogElement()?.textContent).toContain('明确失败：服务端拒绝：文件内容校验失败。');
    expect(dialogElement()?.textContent).toContain('人工核验');
    expect(buttonByText('重试失败项')).toBeTruthy();
    expect(upload.mock.calls.map((call) => call[0].name)).toEqual(['ok.pdf', 'bad.md', 'timeout.pdf']);

    await act(async () => {
      buttonByText('重试失败项')?.click();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => !buttonByText('重试失败项'));
    expect(attempts.get('ok.pdf')).toBe(1);
    expect(attempts.get('bad.md')).toBe(2);
    expect(attempts.get('timeout.pdf')).toBe(1);
    expect(upload).toHaveBeenCalledTimes(4);
    expect(dialogElement()?.textContent).not.toContain('明确失败');
    expect(dialogElement()?.textContent).toContain('有 1 个文件状态不明');
  });

  it('preserves SUCCESS records after returning to edit and never resubmits them', async () => {
    const { host } = await renderUpload();
    await waitFor(() => host.textContent?.includes('选择原始文件') ?? false);
    selectFiles(host, [testFile('done.pdf')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.click());
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => successResult(file, config),
    );
    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    await waitFor(() => dialogElement()?.textContent?.includes('上传结果') ?? false);
    act(() => buttonByText('返回修改')?.click());
    await waitFor(() => !dialogElement());
    expect(host.textContent).toContain('已成功');
    expect(host.textContent).toContain('所选文件均已处理，不会重复提交。');
    expect(buttonByText('上传原始文件')?.disabled).toBe(true);
    expect(upload).toHaveBeenCalledTimes(1);
  });

  it('uses the safe processing defaults for every file in a batch', async () => {
    const { host } = await renderUpload({
      user: qualifiedAdmin,
      options: uploadOptions({ maximum_open_stage: 'PUBLISHED',
        processing_defaults: { target_stage: 'CHUNK', analyze_images: false } }),
    });
    await waitFor(() => host.textContent?.includes('本次分析图片') ?? false);
    selectFiles(host, [testFile('first.pdf'), testFile('second.pdf')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.click());
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => successResult(file, config),
    );
    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    expect(dialogElement()?.textContent).toContain('本次跳过图片分析');
    act(() => buttonByText('确认并上传')?.click());
    await waitFor(() => upload.mock.calls.length === 2);
    for (const [, config] of upload.mock.calls) {
      expect(config).toMatchObject({ targetStage: 'CHUNK', analyzeImages: false });
    }
  });

  it('resets files, classification, and stage while preserving the KB context on Continue Upload', async () => {
    const { host } = await renderUpload({
      user: qualifiedAdmin,
      options: uploadOptions({ maximum_open_stage: 'MARKDOWN' }),
    });
    await waitFor(() => host.textContent?.includes('当前目标阶段：Markdown') ?? false);
    selectFiles(host, [testFile('again.pdf')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="CONFIDENTIAL"]')?.click());
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => successResult(file, config),
    );
    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    expect(dialogElement()?.textContent).toContain('Confidential（保密）');
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    await waitFor(() => dialogElement()?.textContent?.includes('上传结果') ?? false);
    act(() => buttonByText('继续上传')?.click());
    await waitFor(() => !dialogElement());

    expect(upload.mock.calls[0][1]).toEqual({
      kbIds: ['kb-public'],
      confidential: true,
      targetStage: 'MARKDOWN',
    });
    expect(host.textContent).toContain('尚未选择文件');
    expect(host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.checked).toBe(false);
    expect(host.querySelector<HTMLInputElement>('input[value="CONFIDENTIAL"]')?.checked).toBe(false);
    expect(kbCheckbox(host, 'kb-public')?.checked).toBe(true);
    expect(host.textContent).toContain('已选 1 个');
    expect(host.textContent).toContain('服务端开放上限：MARKDOWN');
    expect(host.textContent).toContain('当前目标阶段：Markdown');
  });

  it('shows VLM and grouped vector indexing in upload stages and submits automatic publication', async () => {
    const { host } = await renderUpload({
      user: superAdmin,
      options: uploadOptions({ maximum_open_stage: 'PUBLISHED' }),
      entry: '/documents/upload?kb=kb-public',
    });
    await waitFor(() => host.textContent?.includes('当前目标阶段：向量索引') ?? false);
    const stageButtons = Array.from(host.querySelectorAll<HTMLButtonElement>('button[data-stage]'));
    expect(stageButtons.find((button) => button.dataset.stage === 'VLM_CAPTION')?.textContent)
      .toContain('图片分析');
    expect(stageButtons.some((button) => button.dataset.stage === 'EMBEDDING')).toBe(false);
    expect(stageButtons.some((button) => button.dataset.stage === 'MILVUS')).toBe(false);
    expect(stageButtons.find((button) => button.dataset.stage === 'PUBLISHED')?.textContent)
      .toContain('向量索引');

    selectFiles(host, [testFile('vector.pdf')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.click());
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => ({
        ...successResult(file, config),
        upload_status: '原始文件已上传，处理任务已自动进入队列',
        auto_started: true,
        run_id: 'run-auto-1',
        run_number: 1,
      }),
    );
    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    expect(dialogElement()?.textContent).toContain('向量索引');
    expect(dialogElement()?.textContent).toContain('上传成功后将自动创建处理任务并进入队列');
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });

    await waitFor(() => upload.mock.calls.length === 1);
    expect(upload.mock.calls[0][1].targetStage).toBe('PUBLISHED');
    await waitFor(() => dialogElement()?.textContent?.includes('自动任务 R1') ?? false);
    expect(dialogElement()?.textContent).toContain('处理任务已自动进入队列');
  });

  it('displays readable KB identifiers without UUIDs, supports search/clear, preserves selection, and submits UUIDs', async () => {
    const uuidPrivate = 'd52c3b9c-6172-4bd4-9762-1fa33b7ea52b';
    const uuidPublic = '4edff27c-fdbd-45bc-832b-df6b4fb25bf9';
    const uuidSecret = 'f7b933ee-5d9d-452a-94f3-8decb5570c44';
    const realStyleKbs: UploadKBOption[] = [
      { kb_id: uuidPrivate, name: 'PAPRIVATE', visibility: 'private', confidential: false },
      { kb_id: uuidPublic, name: 'PUBLIC', visibility: 'public', confidential: false },
      { kb_id: uuidSecret, name: 'SASPRIVATE', visibility: 'private', confidential: true },
    ];
    const { host } = await renderUpload({
      user: superAdmin,
      options: uploadOptions({ knowledge_bases: realStyleKbs }),
      entry: '/documents/upload',
    });
    await waitFor(() => host.textContent?.includes('PAPRIVATE') ?? false);

    expect(host.textContent).toContain('PAPRIVATE');
    expect(host.textContent).toContain('PUBLIC');
    expect(host.textContent).toContain('SASPRIVATE');
    expect(host.textContent).not.toContain('d52c3b9c');
    expect(host.textContent).not.toContain('4edff27c');
    expect(host.textContent).not.toContain('f7b933ee');
    expect(host.innerHTML).not.toContain(uuidPrivate);
    expect(host.innerHTML).not.toContain(uuidPublic);
    expect(host.innerHTML).not.toContain(uuidSecret);

    const secretCard = host.querySelector<HTMLElement>('[data-testid="kb-card-SASPRIVATE"]');
    const publicCard = host.querySelector<HTMLElement>('[data-testid="kb-card-PUBLIC"]');
    expect(publicCard?.textContent).toContain('公开');
    expect(publicCard?.textContent).toContain('普通');
    expect(secretCard?.textContent).toContain('私有');
    expect(secretCard?.textContent).toContain('保密');
    const secretChip = Array.from(secretCard?.querySelectorAll<HTMLElement>('.MuiChip-root') ?? [])
      .find((chip) => chip.textContent?.includes('保密'));
    expect(secretChip).toBeTruthy();
    expect(getComputedStyle(secretChip!).backgroundColor).toBe('rgb(254, 243, 199)');

    const setSearch = (value: string) => {
      const input = host.querySelector<HTMLInputElement>('input[placeholder="按知识库标识或名称搜索"]');
      expect(input).toBeTruthy();
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
      act(() => {
        setter?.call(input, value);
        input!.dispatchEvent(new Event('input', { bubbles: true }));
      });
    };

    // Searching by UUID yields empty state
    setSearch('d52c3b9c');
    await waitFor(() => host.textContent?.includes('没有匹配的知识库') ?? false);
    expect(host.querySelector('[data-testid="kb-card-PAPRIVATE"]')).toBeNull();

    // Clear search restores all options
    act(() => buttonByText('清空搜索', host)?.click());
    await waitFor(() => Boolean(host.querySelector('[data-testid="kb-card-PAPRIVATE"]')));

    // Select two KBs and verify count + selected state
    act(() => kbCheckbox(host, 'PAPRIVATE')?.click());
    act(() => kbCheckbox(host, 'SASPRIVATE')?.click());
    expect(host.textContent).toContain('已选 2 个');
    expect(
      host.querySelector<HTMLElement>('[data-testid="kb-card-SASPRIVATE"]')?.getAttribute('data-selected'),
    ).toBe('true');

    // Filter to PUBLIC; selection count persists
    setSearch('PUBLIC');
    await waitFor(() => host.querySelector('[data-testid="kb-card-PAPRIVATE"]') === null);
    expect(host.querySelector('[data-testid="kb-card-PUBLIC"]')).toBeTruthy();
    expect(host.textContent).toContain('已选 2 个');

    // Filter to PAPRIVATE and uncheck it; SASPRIVATE stays selected
    setSearch('PAPRIVATE');
    await waitFor(() => Boolean(host.querySelector('[data-testid="kb-card-PAPRIVATE"]')));
    act(() => kbCheckbox(host, 'PAPRIVATE')?.click());
    expect(host.textContent).toContain('已选 1 个');

    // Clear search via input endAdornment button
    act(() => host.querySelector<HTMLButtonElement>('button[aria-label="清空搜索"]')?.click());
    await waitFor(() => Boolean(host.querySelector('[data-testid="kb-card-SASPRIVATE"]')));
    expect(kbCheckbox(host, 'SASPRIVATE')?.checked).toBe(true);
    expect(kbCheckbox(host, 'PAPRIVATE')?.checked).toBe(false);

    // Submit and verify raw UUID is sent
    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => successResult(file, config),
    );
    selectFiles(host, [testFile('report.pdf')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="CONFIDENTIAL"]')?.click());
    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    await waitFor(() => upload.mock.calls.length === 1);
    expect(upload.mock.calls[0][1]).toEqual({
      kbIds: [uuidSecret],
      confidential: true,
      targetStage: 'UPLOAD',
    });
  });

  it('continues batch upload after a 409 duplicate rejection and excludes duplicate from retry', async () => {
    const { host } = await renderUpload();
    await waitFor(() => host.textContent?.includes('选择原始文件') ?? false);
    selectFiles(host, [testFile('new-a.pdf'), testFile('dup-b.md'), testFile('new-c.md')]);
    act(() => host.querySelector<HTMLInputElement>('input[value="ORDINARY"]')?.click());

    const upload = vi.spyOn(documentManagementApi, 'upload').mockImplementation(
      async (file, config) => {
        if (file.name === 'dup-b.md') {
          throw new ApiError(409, 'DOCUMENT_CONTENT_DUPLICATE');
        }
        return successResult(file, config);
      },
    );

    act(() => buttonByText('上传原始文件')?.click());
    await waitFor(() => Boolean(dialogElement()));
    await act(async () => {
      buttonByText('确认并上传')?.click();
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    await waitFor(() => dialogElement()?.textContent?.includes('上传结果') ?? false);
    expect(upload).toHaveBeenCalledTimes(3);
    expect(dialogElement()?.textContent).toContain('重复拒绝');
    expect(dialogElement()?.textContent).toContain('检测到相同文件内容，已阻止重复上传。请使用已有文档关联功能。');
    expect(buttonByText('重试失败项', dialogElement()!)).toBeUndefined();
  });
});

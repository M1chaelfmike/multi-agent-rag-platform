export class ApiError extends Error {
  constructor(public status: number, public detail: unknown) {
    super(messageFor(detail, status));
    this.name = 'ApiError';
  }
}

export class UploadOutcomeUnknownError extends Error {
  readonly outcomeUnknown = true;

  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'UploadOutcomeUnknownError';
  }
}

export function isUploadOutcomeUnknownError(error: unknown): error is UploadOutcomeUnknownError {
  return error instanceof UploadOutcomeUnknownError
    || (error instanceof Error && (error as Error & { outcomeUnknown?: boolean }).outcomeUnknown === true);
}

export function isDocumentDuplicateError(error: unknown): boolean {
  if (!(error instanceof ApiError)) return false;
  return error.detail === 'DOCUMENT_CONTENT_DUPLICATE'
    || error.detail === 'DOCUMENT_CONTENT_SAME_AS_CURRENT';
}

const messages: Record<string, string> = {
  SOURCE_SCOPE_UNAVAILABLE: '所选资料已失效、不可检索或无法访问，请重新选择资料范围。',
  CONSOLE_ORIGIN_NOT_ALLOWED: '当前入口不在后端允许的来源内，请使用部署地址。',
  CONSOLE_ORIGIN_REQUIRED: '缺少同源浏览器来源标识，已拒绝本次管理请求。',
  MODEL_DELETE_REFERENCED: '模型仍被业务引用，请先解除绑定或等待任务完成。',
  MODEL_DELETE_IMPACT_CHANGED: '依赖状态已变化，请关闭窗口并重新检查。',
  MODEL_DELETE_BUSY: '其他业务正在写入依赖数据，请稍后重试。',
  MODEL_DELETE_MIGRATION_REQUIRED: '当前数据库尚未支持模型删除，请升级部署。',
  MODEL_DISABLED: '该模型已停用，禁止新任务及已有知识库继续调用。',
  MODEL_DISABLE_IMPACT_CHANGED: '影响预检后依赖关系发生并发变更，请核对最新影响范围后重新确认停用。',
  MODEL_DISABLE_CONFIRMATION_REQUIRED: '停用模型需要先查看影响范围并明确确认。',
  MODEL_CANONICAL_ID_REQUIRED: '请使用统一模型 ID，而不是内部 Caption 记录。',
  MODEL_CANONICAL_ADOPTION_REQUIRED: '模型存在历史身份冲突，需人工处理后才能修改。',
  MODEL_CANONICAL_REGISTRATION_REQUIRED: '请通过统一模型注册入口添加模型。',
  MODEL_CANONICAL_EDIT_REQUIRED: '请通过统一模型编辑入口修改配置。',
  MODEL_CANONICAL_SINGLE_EDIT_REQUIRED: '一次只能修改一个配置范围。',
  MODEL_VISION_DECLARATION_CONFLICT: '图片模态声明与历史 Caption 记录冲突。',
  MODEL_VISION_REMOVED: 'Vision 已移除，请先恢复能力声明。',
  MODEL_VISION_UNSUPPORTED: '模型或适配器不支持图片输入。',
  MODEL_VISION_VERIFICATION_REQUIRED: 'Vision 尚无当前有效的验证证据。',
  MODEL_VISION_TRANSPORT_MISMATCH: 'Chat 与 Vision 的连接契约不一致。',
  MODEL_VISION_REMOVE_CONFIRMATION_REQUIRED: '移除 Vision 前必须确认影响范围。',
  MODEL_ENABLE_BEFORE_HIDE: '请先启用模型，再隐藏。',
  MODEL_FEATURE_NOT_DECLARED: '请先添加该能力，再进行验证。',
  MODEL_FEATURE_NOT_REGISTRABLE: '该能力不能独立注册。',
  MODEL_SEMANTIC_IDENTITY_MISMATCH: '模型语义身份与关联记录不一致。',
  DEFAULT_MODELS_ROW_VERSION_MISMATCH: '默认模型配置已更新，请刷新后重试。',
  MODEL_NOT_VERIFIED: '请验证模型可用性。',
  MODEL_MANAGEMENT_DISABLED: '当前部署未启用模型管理（需配置服务端管理凭据）。',
  MODEL_ADMIN_AUTH_REQUIRED: '需要管理员解锁后才能执行模型目录修改、验证或审计查看。',
  MODEL_ADMIN_RATE_LIMITED: '管理凭据尝试过于频繁，请稍后再试。',
  MODEL_IDENTITY_ALREADY_EXISTS: '该 Provider 下已存在相同的能力与 API Model ID。',
  MODEL_ROW_VERSION_MISMATCH: '模型记录已被其他操作更新，请刷新后重试。',
  MODEL_VERIFICATION_REQUIRED: '模型尚未通过当前 Provider 配置的主动验证，无法启用或设为默认。',
  MODEL_VERIFICATION_IN_PROGRESS: '该模型正在验证中，请等待当前验证完成。',
  MODEL_SEMANTIC_IDENTITY_IMMUTABLE: '已验证或内置模型的语义身份字段不可覆盖修改。',
  MODEL_NOT_SELECTABLE: '模型未启用或已隐藏，当前不可选择。',
  MODEL_VECTOR_IDENTITY_CONFLICT: '检测到 Embedding 向量维度与历史身份冲突，已阻止启用。',
  MODEL_METADATA_CAPABILITY_MISMATCH: '所填元数据字段与当前模型能力不匹配。',
  MODEL_NOT_FOUND: '未找到对应的模型记录。',
  MODEL_REGISTRY_MIGRATION_REQUIRED: '数据库尚未升级至模型目录版本（0011+）。',
  PROVIDER_DISABLED: '该 Provider 当前已禁用。',
  PROVIDER_NOT_CONFIGURED: '该 Provider 缺少必要的部署连接配置或 Secret。',
  PROVIDER_NOT_FOUND: '未找到对应的 Provider 配置。',
  PROVIDER_CAPABILITY_UNSUPPORTED: '该 Provider 不支持所选模型能力。',
  CLOUD_PROVIDER_REQUIRES_HTTPS: '云端 Provider 地址必须使用 HTTPS。',
  RETRIEVAL_PROVIDER_MISMATCH: '同一知识库内不允许混用不同 Provider 的 Embedding 与 Reranker。',
  RETRIEVAL_PROVIDER_UNSUPPORTED: '该 Provider 不支持知识库检索绑定。',
  KB_EMBEDDING_NOT_BOUND: '请先为知识库绑定 Embedding 模型。',
  KB_EMBEDDING_MISMATCH: '所选模型与知识库绑定不一致。',
  KB_EMBEDDING_REBUILD_REQUIRED: '当前索引需要通过安全重建切换模型。',
  KB_EMBEDDING_REBUILD_IN_PROGRESS: '知识库正在重建，请稍后再试。',
  KB_RERANKER_VERSION_MISMATCH: 'Reranker 绑定已被更新，请刷新后重试。',
  SEARCH_RERANKER_PAIR_MISMATCH: 'Reranker 与当前索引的 Embedding 配对不一致。',
  SEARCH_RERANKER_REQUIRES_READY_INDEX: '知识库暂无可用于重排序的索引。',
  SEARCH_FINAL_TOP_K_EXCEEDS_CANDIDATE_TOP_K: '返回 Top-K 不能大于向量候选 Top-K。',
  SEARCH_FINAL_TOP_K_EXCEEDS_KEYWORD_TOP_K: '返回 Top-K 不能大于关键词候选 Top-K。',
  INDEX_EXPLICIT_REBUILD_REQUIRED: '替换当前文档索引需要明确确认。',
  INDEX_RUN_NOT_COMPLETED_OR_OUTSIDE_KB: '请使用属于当前知识库且已完成的处理记录。',
  KNOWLEDGE_BASE_INDEXING: '索引任务进行中，暂时无法删除知识库。',
  RECAPTION_REQUIRES_COMPLETED_RUN: '请先选择一个已完成的处理版本。',
  RECAPTION_REQUIRES_DURABLE_MODE: '图片解读任务需要后台 Worker。',
  RECAPTION_LOCAL_SOURCE_UNAVAILABLE: '这个版本的本地 PDF 或解析产物不可用。',
  RECAPTION_NO_IMAGES: '这个版本没有可重新生成解读的图片。',
  RECAPTION_SOURCE_ARTIFACTS_UNVERIFIED: '这个版本缺少已验证的解析产物。',
  RECAPTION_SOURCE_INTEGRITY_MISMATCH: '原 PDF 或解析文件与已登记的校验值不一致。',
  RECAPTION_REQUEST_CONFLICT: '本次请求与已提交的配置不同，请重新打开对话框。',
  RECAPTION_STAGING_FAILED: '无法准备本次图片解读，请检查后端存储。',
  AUTHENTICATION_REQUIRED: '请先登录。',
  FORBIDDEN: '没有权限执行此操作。',
  INVALID_REQUEST: '请求参数无效。',
  TRY_LATER: '尝试过于频繁，请稍后再试。',
  USER_NOT_FOUND: '用户不存在。',
  USER_ALREADY_EXISTS: '工号已存在，不能重复分配。',
  INVALID_USER_STATE: '当前账号状态不允许执行此操作。',
  SUPER_ADMIN_ALREADY_EXISTS: '超级管理员已初始化。',
  CURRENT_PASSWORD_INVALID: '当前密码不正确。',
  SELF_ROLE_FORBIDDEN: '不能修改自己的角色。',
  SELF_STATUS_FORBIDDEN: '不能停用或启用自己。',
  SELF_DELETE_FORBIDDEN: '不能删除自己。',
  SELF_OPERATION_FORBIDDEN: '不允许通过用户管理修改超级管理员自身账号。',
  SELF_PASSWORD_CHANGE_REQUIRED: '请通过个人设置验证当前密码后修改。',
  NOT_FOUND: '资源不存在，或当前账号无权访问。',
  REQUEST_CONFLICT: '数据已更新或当前状态不允许该操作，请刷新后重试。',
  UNAVAILABLE: '服务暂不可用，请稍后重试。',
  DEPENDENCIES_PENDING: '服务端依赖尚未就绪或当前路由未开放，请稍后重试。',
  DOCUMENT_TOO_LARGE: '文件超过服务端允许的大小限制。',
  DOCUMENT_CONTENT_DUPLICATE: '检测到相同文件内容，已阻止重复上传。请使用已有文档关联功能。',
  DOCUMENT_CONTENT_SAME_AS_CURRENT: '替换文件与当前文档内容完全相同，无需创建新版本。',
  TASK_CENTER_V5_SCOPE_UNAVAILABLE: '当前任务中心尚未接入 V5 知识库权限范围，无法向 ADMIN 展示全局任务。',
  'official document uploads require MinIO original storage': '当前部署未启用 MinIO 原始文件存储，无法执行正式上传。',
  'document publication failed': '对象存储写入失败，本次上传未入库，请稍后重试。',
  'document staging failed': '服务端暂存上传文件失败，请稍后重试。',
  'invalid filename': '文件名无效。',
  'only PDF and Markdown files are supported': '仅支持 PDF / MD 文件。',
  'document exceeds the configured limit': '文件超过服务端允许的大小限制。',
  'invalid PDF file': 'PDF 文件内容无效或已损坏。',
  'Markdown must be UTF-8': 'Markdown 文件必须使用 UTF-8 编码。',
  'Markdown contains a null byte': 'Markdown 文件包含非法空字符。',
};
function messageFor(detail: unknown, status: number) {
  if (typeof detail === 'string' && detail) return messages[detail] ?? detail;
  if (Array.isArray(detail)) {
    return detail.map((issue: { loc?: string[]; msg?: string }) =>
      [issue.loc?.join(' › '), issue.msg].filter(Boolean).join(' · ')).join('\n');
  }
  if (detail && typeof detail === 'object') {
    if ('message' in detail && typeof detail.message === 'string' && detail.message) return detail.message;
    if ('code' in detail && typeof detail.code === 'string' && detail.code) return messages[detail.code] ?? detail.code;
  }
  return '服务请求失败（HTTP ' + status + '）。';
}

export function pathWith(path: string, params: Record<string, string | number | undefined>) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) if (value !== undefined && value !== '') search.set(key, String(value));
  return search.size ? path + '?' + search : path;
}
function unfold<T>(payload: unknown, status: number, ok: boolean): T {
  if (!ok) {
    const detail = payload && typeof payload === 'object' && 'detail' in payload ? payload.detail : undefined;
    throw new ApiError(status, detail);
  }
  return payload as T;
}
export async function request<T>(path: string, options: {
  method?: string;
  body?: unknown;
  signal?: AbortSignal;
  timeout?: number;
  headers?: Record<string, string>;
} = {}) {
  const timeout = AbortSignal.timeout(options.timeout ?? 20000);
  const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;
  const method = options.method ?? (options.body === undefined ? 'GET' : 'POST');
  const headers: Record<string, string> = { ...options.headers };
  if (options.body !== undefined) headers['Content-Type'] = 'application/json';
  if (!['GET', 'HEAD', 'OPTIONS'].includes(method.toUpperCase())) headers['X-CDP-CSRF'] = '1';
  try {
    const response = await fetch(path, {
      method,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      headers: Object.keys(headers).length ? headers : undefined,
      credentials: 'same-origin',
      signal,
    });
    if (response.status === 204) return undefined as T;
    const payload: unknown = await response.json().catch((error: unknown) => {
      if (signal.aborted) throw error;
      if (response.ok) throw new Error('服务返回了无法解析的 JSON。');
      return undefined;
    });
    return unfold<T>(payload, response.status, response.ok);
  } catch (error) {
    if (options.signal?.aborted) throw options.signal.reason;
    if (timeout.aborted) throw new Error('服务请求超时，请稍后重试。', { cause: error });
    if (error instanceof TypeError) throw new Error('无法连接后端，请检查服务与网络。', { cause: error });
    throw error;
  }
}
export const api = <T>(path: string, options?: Parameters<typeof request<T>>[1]) => request<T>('/api/v1' + path, options);

export function uploadMultipart<T>(path: string, body: FormData, onProgress: (value: number) => void, signal?: AbortSignal) {
  return new Promise<T>((resolve, reject) => {
    signal?.throwIfAborted();
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/v1' + path);
    xhr.setRequestHeader('X-CDP-CSRF', '1');
    xhr.timeout = 15 * 60 * 1000;
    xhr.responseType = 'json';
    const cancel = () => xhr.abort();
    signal?.addEventListener('abort', cancel, { once: true });
    xhr.addEventListener('loadend', () => signal?.removeEventListener('abort', cancel));
    xhr.upload.addEventListener('progress', (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total * 100);
    });
    xhr.onload = () => {
      const ok = xhr.status >= 200 && xhr.status < 300;
      if (ok) {
        if (xhr.response && typeof xhr.response === 'object') {
          resolve(xhr.response as T);
        } else {
          reject(new UploadOutcomeUnknownError(
            '服务端已响应，但上传结果无法确认。请先人工核验该文件是否已入库，不要直接重试。',
          ));
        }
        return;
      }
      if (xhr.status === 502 || xhr.status === 504) {
        reject(new UploadOutcomeUnknownError(
          '服务端网关超时或响应中断，上传结果不明确。请先人工核验该文件是否已入库，不要直接重试。',
        ));
        return;
      }
      try { resolve(unfold<T>(xhr.response, xhr.status, false)); }
      catch (error) { reject(error); }
    };
    xhr.onerror = () => reject(new UploadOutcomeUnknownError(
      '上传连接中断，服务端结果不明确。请先人工核验该文件是否已入库，不要直接重试。',
    ));
    xhr.ontimeout = () => reject(new UploadOutcomeUnknownError(
      '上传响应超时，服务端结果不明确。请先人工核验该文件是否已入库，不要直接重试。',
    ));
    xhr.onabort = () => reject(new DOMException('上传请求已取消', 'AbortError'));
    xhr.send(body);
  });
}

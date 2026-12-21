"use strict";

const byId = id => document.getElementById(id);
const state = {
  knowledgeBases: [], docs: [], indexes: [], models: [], builds: [], runs: [],
  offset: 0, chunkRequest: 0, libraryRequest: 0, runListRequest: 0, runRequest: 0,
  historyOffset: 0, historyRequest: 0, retrying: new Set(), compatibility: null
};
const chunkPageSize = 20;
const historyPageSize = 20;
const chunkPageButtons = document.querySelectorAll("[data-chunk-page]");
const titles = {library: "知识库", processing: "上传与处理", documents: "文档与 Chunk",
  indexing: "向量索引", search: "检索与重排序"};
const statuses = {queued: "排队中", running: "运行中", completed: "已完成", failed: "失败",
  interrupted: "已中断", partial_failed: "部分失败", cancelled: "已取消", ready: "已生效",
  verified: "实际验证通过", unavailable: "不可用", unchecked: "待验证", disabled: "未配置", deprecated: "已下线",
  chunks: "准备 Chunk", embedding: "生成并写入向量", publishing: "校验后发布", published: "已发布",
  already_indexed: "已复用现有索引", active: "启用", archived: "已归档"};
const apiErrors = {
  KNOWLEDGE_BASE_INDEXING: "此知识库还有索引任务。任务结束后即可删除。",
  RETRY_REQUIRES_DURABLE_RUN: "此旧版记录无法断点重试。可以重新上传 PDF。",
  RETRY_RUN_PROVENANCE_INVALID: "此记录的任务来源已变更，无法断点重试。",
  RETRY_INPUT_CHECKSUM_MISMATCH: "原始 PDF 已变更，无法断点重试。",
  RETRY_REQUIRES_FAILED_OR_INTERRUPTED_RUN: "任务状态已变更，请刷新处理记录后再试。",
  KB_EMBEDDING_NOT_BOUND: "请先绑定知识库的 Embedding 模型。",
  KB_EMBEDDING_MISMATCH: "模型配置与该知识库的 Embedding 绑定不同。",
  KB_EMBEDDING_REBUILD_REQUIRED: "该库已有索引。请通过整库重建更换 Embedding。",
  KB_EMBEDDING_REBUILD_IN_PROGRESS: "知识库正在重建。完成后可继续创建索引。",
  KB_EMBEDDING_INDEX_SET_CHANGED: "重建期间已索引文档发生变化。请再次发起重建。",
  MODEL_SNAPSHOT_CONFIGURATION_CHANGED: "绑定的模型配置已发生变化。请核对服务配置或使用整库重建。",
  P5_FINAL_MARKDOWN_MISSING_OR_AMBIGUOUS: "这条记录暂无可预览的 Markdown。"
};
const label = value => statuses[value] || value || "—";
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const formatTime = value => value ? new Date(value).toLocaleString() : "—";
const docTitle = doc => doc.title || doc.original_filename || "未命名文档 " + doc.id.slice(0, 8);
const currentKb = () => state.knowledgeBases.find(kb => kb.id === byId("kb").value);
const isActiveKb = () => currentKb()?.status === "active";
const isPending = run => run?.status === "queued" || run?.status === "running";

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function notify(text, error = false) {
  const node = byId("notice");
  node.hidden = !text;
  node.textContent = text;
  node.toggleAttribute("data-error", error);
}

async function api(path, payload, method = payload === undefined ? "GET" : "POST") {
  const options = {method};
  if (payload !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(payload);
  }
  const response = await fetch("/api/v1" + path, options);
  if (response.status === 204) return;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    const messages = Array.isArray(detail) ? detail.map(item => item.msg).join("，")
      : typeof detail === "string" ? detail : detail?.code || detail?.message;
    throw new Error(apiErrors[messages] || messages || "HTTP " + response.status);
  }
  return data;
}

function listen(node, event, handler) {
  node.addEventListener(event, async ev => {
    try { await handler(ev); } catch (error) { notify(error.message, true); }
  });
}

function bind(id, event, handler) {
  listen(byId(id), event, handler);
}

function action(text, handler, className = "secondary") {
  const button = el("button", text, className);
  button.type = "button";
  listen(button, "click", handler);
  return button;
}

async function allItems(path) {
  const items = [];
  const separator = path.includes("?") ? "&" : "?";
  while (true) {
    const page = await api(path + separator + "limit=100&offset=" + items.length);
    items.push(...page.items);
    if (!page.items.length || items.length >= page.total) return items;
  }
}

function options(select, items, value, placeholder = "请选择") {
  select.replaceChildren();
  if (!items.length) {
    select.append(new Option(placeholder, ""));
    select.disabled = true;
    return;
  }
  for (const item of items) {
    const option = new Option(item.label, item.id);
    option.disabled = Boolean(item.disabled);
    select.append(option);
  }
  const firstEnabled = items.find(item => !item.disabled);
  select.disabled = !firstEnabled;
  select.value = items.some(item => item.id === value && !item.disabled) ? value : firstEnabled?.id || "";
}

function activateView() {
  const requested = location.hash.slice(1);
  const view = Object.hasOwn(titles, requested) ? requested : "library";
  byId("workspace-title").textContent = titles[view];
  for (const name of Object.keys(titles)) {
    byId(name).hidden = name !== view;
    const link = document.querySelector("nav a[href='#" + name + "']");
    if (name === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

function modelLabel(config) {
  if (!config) return "—";
  return (config.provider === "local" ? "Local" : "Cloud") + " / " + config.model
    + (config.dimension ? " · " + config.dimension + " 维" : "");
}

function picker(id, purpose, changed) {
  const root = byId(id);
  const controls = el("div", null, "model-controls");
  const provider = el("select"), model = el("select");
  provider.id = id + "-provider";
  model.id = id + "-choice";
  const providerLabel = el("label", "Provider"), modelField = el("label", "模型");
  providerLabel.append(provider);
  modelField.append(model);
  const button = el("button", "验证模型", "secondary"), status = el("p", null, "muted");
  button.type = "button";
  status.setAttribute("aria-live", "polite");
  controls.append(providerLabel, modelField, button);
  root.replaceChildren(controls, status);
  const entries = state.models.filter(item => item.purpose === purpose);
  const fallback = entries.find(item => item.default);
  const providers = ["local", "cloud"].filter(value => entries.some(item => item.provider === value));
  options(provider, providers.map(value => ({id: value, label: value === "local" ? "Local" : "Cloud"})), fallback?.provider);
  const current = () => entries.find(item => item.provider === provider.value && item.model === model.value);
  const showStatus = () => {
    const item = current();
    status.textContent = item ? label(item.status) + (item.dimension ? " · " + item.dimension + " 维" : "")
      + (item.context_tokens ? " · 输入上限 " + item.context_tokens + " tokens" : "")
      + (item.paired_reranker ? " · 配对 Reranker " + item.paired_reranker : "")
      + (item.error ? " · " + item.error : "") : "无可用模型";
    button.disabled = !item || !item.enabled;
  };
  const choose = preferred => {
    const group = entries.filter(item => item.provider === provider.value);
    options(model, group.map(item => ({
      id: item.model, label: item.display_name + (item.status === "deprecated" ? "（已下线）" : ""),
      disabled: !item.enabled
    })), preferred || group.find(item => item.default)?.model);
    showStatus();
    changed?.();
  };
  provider.addEventListener("change", () => choose());
  model.addEventListener("change", () => { showStatus(); changed?.(); });
  button.addEventListener("click", async () => {
    const item = current();
    button.disabled = true;
    status.textContent = "正在发送能力验证样例…";
    try {
      const result = await api("/models/probe", {purpose, provider: item.provider, model: item.model});
      Object.assign(item, result);
    } catch (error) {
      notify(error.message, true);
    } finally { showStatus(); }
  });
  choose();
  const choice = () => {
    const item = current();
    return item?.enabled ? {provider: item.provider, model: item.model} : null;
  };
  choice.select = config => {
    if (!config || !providers.includes(config.provider)) return;
    provider.value = config.provider;
    choose(config.model);
  };
  return choice;
}

let captionChoice, embeddingChoice;

async function loadKnowledgeBases(selected) {
  const previous = selected ?? byId("kb").value;
  state.knowledgeBases = await allItems("/knowledge-bases");
  options(byId("kb"), state.knowledgeBases.map(kb => ({
    id: kb.id, label: kb.name + (kb.status === "archived" ? "（已归档）" : "")
  })), state.knowledgeBases.some(kb => kb.id === previous) ? previous
    : state.knowledgeBases.find(kb => kb.status === "active")?.id, "暂无知识库");
  if (byId("kb").value !== previous) state.outsideDocument = null;
  await refreshLibrary();
}

function renderKnowledgeBase() {
  const kb = currentKb();
  byId("kb-details").hidden = !kb;
  byId("kb-name").textContent = kb?.name || "";
  byId("kb-status").textContent = kb ? label(kb.status) : "";
  byId("kb-description").textContent = kb?.description || "";
  byId("kb-description").hidden = !kb?.description;
  byId("add-existing").disabled = byId("add-pdf").disabled = !isActiveKb();
  byId("submit-upload").disabled = !isActiveKb() || state.uploading;
  byId("history-scope").options[1].disabled = !kb;
  if (!kb) byId("history-scope").value = "all";
}

function renderDocumentOptions(selected) {
  const documents = [...state.docs];
  if (state.outsideDocument && !documents.some(doc => doc.id === state.outsideDocument.id)) {
    documents.push(state.outsideDocument);
  }
  options(byId("document"), documents.map(doc => ({id: doc.id, label: docTitle(doc)})), selected, "暂无文档");
}

async function openDocument(documentId, runId) {
  const request = (state.openRequest || 0) + 1;
  state.openRequest = request;
  const kb = byId("kb").value;
  if (!state.docs.some(doc => doc.id === documentId)) {
    const doc = await api("/documents/" + documentId);
    if (request !== state.openRequest || kb !== byId("kb").value) return;
    state.outsideDocument = doc;
  }
  renderDocumentOptions(documentId);
  location.hash = "documents";
  await refreshRuns(runId);
}

async function refreshLibrary() {
  const kb = byId("kb").value, request = ++state.libraryRequest;
  const previous = byId("document").value;
  renderKnowledgeBase();
  if (kb !== state.embeddingKb) {
    state.embedding = null;
    state.indexes = [];
    resetCompatibility();
    renderBindings();
  }
  const prefix = "/knowledge-bases/" + kb;
  const [docs, vectors] = kb ? await Promise.all([
    allItems(prefix + "/documents"),
    Promise.all([api(prefix + "/vector-indexes"), api(prefix + "/vector-index-jobs"), api(prefix + "/embedding")])
      .catch(error => ({error}))
  ]) : [[], [{items: []}, {items: []}]];
  if (request !== state.libraryRequest || kb !== byId("kb").value) return;
  state.docs = docs;
  state.indexes = vectors[0]?.items || [];
  const bindingKey = kb + ":" + (vectors[2]?.binding?.fingerprint || "");
  state.embeddingKb = kb;
  state.embedding = vectors[2] || null;
  if (bindingKey !== state.embeddingKey) {
    state.embeddingKey = bindingKey;
    embeddingChoice?.select(state.embedding?.binding);
  }
  byId("metric-docs").textContent = docs.length;
  byId("metric-indexes").textContent = state.indexes.length;
  byId("metric-chunks").textContent = state.indexes.reduce((sum, row) => sum + row.chunk_count, 0);
  byId("empty-library").hidden = Boolean(docs.length);
  byId("empty-library").textContent = kb ? "此知识库暂无文档。" : "选择或创建知识库后查看文档。";
  const rows = docs.map(doc => {
    const index = state.indexes.find(row => row.document_id === doc.id);
    const actions = el("div", null, "row-actions"), cell = el("td");
    actions.append(action("打开", () => openDocument(doc.id)), action("编辑", () => editDocument(doc)),
      action("移除", async () => {
        if (kb !== byId("kb").value || !window.confirm("从「" + currentKb().name + "」移除「"
            + docTitle(doc) + "」？原始 PDF 和处理记录会保留。")) return;
        await api(prefix + "/documents/" + doc.id, undefined, "DELETE");
        await refreshLibrary();
        notify("文档已从知识库移除");
      }, "danger"));
    cell.append(actions);
    const row = el("tr");
    row.append(el("td", docTitle(doc)), el("td", index ? modelLabel(index.model_config) : "待索引"),
      el("td", index?.chunk_count || "—"), cell);
    return row;
  });
  byId("library-rows").replaceChildren(...rows);
  renderDocumentOptions(previous);
  resetCompatibility();
  renderBindings();
  await refreshRuns();
  if (request !== state.libraryRequest || kb !== byId("kb").value) return;
  if (vectors[1]?.items.length) {
    const job = vectors[1].items[0];
    renderJob(job);
    if (["queued", "running"].includes(job.status) && state.polledJob !== job.id) {
      pollIndex(job.id, kb).catch(error => notify(error.message, true));
    }
  } else {
    byId("index-progress").hidden = true;
    byId("index-details").textContent = vectors.error ? vectors.error.message : "提交任务后可查看阶段和进度。";
  }
}

async function refreshRuns(selected) {
  const documentId = byId("document").value, previous = selected || byId("run").value;
  const request = ++state.runListRequest;
  const runs = documentId ? await allItems("/processing-runs?document_id=" + documentId) : [];
  if (request !== state.runListRequest || documentId !== byId("document").value) return;
  state.runs = runs;
  const doc = state.docs.find(item => item.id === documentId) || state.outsideDocument;
  byId("document-details").textContent = documentId && doc ? [
    doc.document_type, doc.language, doc.doi && "DOI " + doc.doi,
    doc.page_count && doc.page_count + " 页"
  ].filter(Boolean).join(" · ") : "";
  const display = run => ({id: run.id, label: label(run.status) + " · " + formatTime(run.created_at) + " · " + run.id.slice(0, 8)});
  options(byId("run"), state.runs.map(display), previous, "暂无 ProcessingRun");
  const canIndex = isActiveKb() && state.docs.some(doc => doc.id === documentId);
  options(byId("index-run"), canIndex ? state.runs.filter(run => run.status === "completed").map(display) : [],
    byId("run").value, "暂无可索引的已完成记录");
  resetCompatibility();
  await showRun();
}

function showDialog(id) {
  const dialog = byId(id);
  dialog.querySelector(".dialog-error").hidden = true;
  dialog.showModal();
  return dialog;
}

function editKnowledgeBase(kb) {
  const form = byId("edit-kb-form");
  form.dataset.kbId = kb.id;
  for (const name of ["name", "description", "status"]) form.elements[name].value = kb[name] ?? "";
  showDialog("kb-dialog");
}

function editDocument(doc) {
  const form = byId("edit-document-form");
  form.dataset.documentId = doc.id;
  for (const field of ["title", "doi", "language", "page_count", "document_type"]) {
    form.elements[field].value = doc[field] ?? "";
  }
  showDialog("document-dialog");
}

function renderAttachChoices() {
  const select = byId("attach-document");
  const search = byId("attach-search").value.trim().toLocaleLowerCase();
  const choices = state.attachChoices.filter(doc => docTitle(doc).toLocaleLowerCase().includes(search));
  options(select, choices.map(doc => ({id: doc.id, label: docTitle(doc)})), select.value, "没有匹配的文档");
  byId("attach-status").textContent = choices.length ? choices.length + " 份可添加的文档"
    : "没有匹配且尚未加入此库的文档。";
  byId("attach-submit").disabled = !select.value;
}

async function openAttachDialog() {
  const kb = currentKb();
  if (!isActiveKb()) return;
  const documents = await allItems("/documents");
  if (kb.id !== byId("kb").value || !isActiveKb() || byId("attach-dialog").open) return;
  const existing = new Set(state.docs.map(doc => doc.id));
  state.attachChoices = documents.filter(doc => !existing.has(doc.id));
  byId("attach-form").dataset.kbId = kb.id;
  byId("attach-search").value = "";
  renderAttachChoices();
  showDialog("attach-dialog");
}

function bindDialog(id, save, followUp, message) {
  bind(id, "submit", async event => {
    event.preventDefault();
    const form = event.currentTarget, dialog = form.closest("dialog");
    if (dialog.dataset.saving) return;
    const errorNote = form.querySelector(".dialog-error");
    const submit = form.querySelector("[type=submit]");
    const cancel = form.querySelector("[data-close-dialog]");
    errorNote.hidden = true;
    dialog.dataset.saving = "true";
    submit.disabled = cancel.disabled = true;
    let result;
    try {
      result = await save(form, new FormData(form));
      dialog.close();
    } catch (error) {
      errorNote.textContent = error.message;
      errorNote.hidden = false;
      return;
    } finally {
      delete dialog.dataset.saving;
      submit.disabled = cancel.disabled = false;
    }
    notify(message);
    await followUp(result);
  });
}

const markdownParser = new marked.Marked({
  gfm: true,
  extensions: [{
    name: "chartTable",
    level: "block",
    tokenizer(source) {
      // MinerU wraps chart data in a disclosure and may leave blank lines between table rows.
      const wrapper = /^ {0,3}<details\b[^>\n]*>[ \t\n]*<summary>[ \t]*line[ \t]*<\/summary>[ \t]*\n/i.exec(source);
      if (!wrapper) return;
      const rows = /^(?:[ \t]*\n)*(?:[ \t]{0,3}\|[^\n]*(?:\n(?:[ \t]*\n)*|$))+/.exec(source.slice(wrapper[0].length));
      if (!rows) return;
      const table = rows[0].split("\n").filter(row => row.trim()).join("\n");
      const tokens = this.lexer.blockTokens(table);
      if (tokens.length === 1 && tokens[0].type === "table") {
        return {type: "chartTable", raw: wrapper[0] + rows[0], tokens};
      }
    },
    renderer(token) {
      return this.parser.parse(token.tokens);
    }
  }]
});

const previewTags = [
  "a", "blockquote", "br", "caption", "code", "del", "details", "em", "figure", "figcaption",
  "h1", "h2", "h3", "h4", "h5", "h6", "hr", "img", "input", "li", "ol", "p", "pre",
  "strong", "sub", "summary", "sup", "table", "tbody", "td", "th", "thead", "tfoot", "tr", "ul"
];

function renderMarkdown(markdown, container) {
  const fragment = DOMPurify.sanitize(markdownParser.parse(markdown), {
    ALLOWED_TAGS: previewTags,
    ALLOWED_ATTR: ["align", "alt", "checked", "colspan", "disabled", "href", "rowspan", "scope", "src", "start", "title", "type"],
    ALLOW_DATA_ATTR: false,
    RETURN_DOM_FRAGMENT: true
  });
  for (const label of fragment.querySelectorAll("blockquote > p > strong:first-child")) {
    if (/^图片解读\s*[（(]\s*AI\s*生成\s*[，,]\s*待核验\s*[）)]\s*[：:]$/.test(label.textContent.trim())) {
      label.textContent = "图片解读：";
    }
  }
  for (const summary of fragment.querySelectorAll("summary")) {
    const title = summary.textContent.trim();
    if (title && title.toLowerCase() !== "line") summary.replaceWith(el("p", title));
    else summary.remove();
  }
  for (const disclosure of fragment.querySelectorAll("details")) {
    disclosure.replaceWith(...disclosure.childNodes);
  }
  for (const image of fragment.querySelectorAll("img")) {
    let path;
    const source = image.getAttribute("src");
    try { if (source) path = new URL(source, location.origin).pathname; } catch {}
    if (path?.startsWith("/api/v1/assets/documents/")) {
      image.src = path;
      image.loading = "lazy";
    } else {
      image.replaceWith(document.createTextNode(image.alt));
    }
  }
  for (const task of fragment.querySelectorAll("input")) {
    if (task.type === "checkbox") task.disabled = true;
    else task.remove();
  }
  for (const table of fragment.querySelectorAll("table")) {
    const wrap = el("div", null, "table-wrap");
    table.replaceWith(wrap);
    wrap.append(table);
  }
  container.replaceChildren(fragment);
}

async function showRun() {
  const id = byId("run").value, request = ++state.runRequest;
  state.currentRun = null;
  byId("run-details").textContent = id ? "正在读取处理记录…" : "暂无处理记录。";
  byId("retry-run").hidden = true;
  byId("refresh-run").disabled = !id;
  byId("markdown-preview").replaceChildren();
  byId("markdown-source").hidden = true;
  byId("markdown-preview").hidden = false;
  byId("toggle-source").disabled = true;
  state.builds = [];
  options(byId("chunk-build"), [], null, "暂无 ChunkBuild");
  await showChunks(0);
  if (!id) return;
  const run = await api("/processing-runs/" + id);
  if (request !== state.runRequest || id !== byId("run").value) return;
  state.currentRun = run;
  byId("retry-run").hidden = !run.can_retry;
  byId("retry-run").disabled = state.retrying.has(id);
  const model = run.model_config;
  byId("run-details").replaceChildren(el("p", [label(run.status), run.current_stage, run.quality_status,
    model ? modelLabel(model) : "历史任务无模型快照", model ? "并发 " + model.concurrency + " / 重试 " + model.retries : null,
    "尝试 " + run.attempt_count + "/" + run.max_attempts].filter(Boolean).join(" · ")),
  el("p", "提交 " + formatTime(run.created_at) + (run.finished_at ? " · 结束 " + formatTime(run.finished_at)
    : run.next_retry_at ? " · 下次重试 " + formatTime(run.next_retry_at) : "")));
  if (run.error_message) byId("run-details").append(el("p", run.error_message, "preserve-lines"));
  if (run.status !== "completed") return;
  let content;
  try {
    content = await api("/processing-runs/" + id + "/content");
  } catch (error) {
    if (request === state.runRequest) byId("markdown-preview").append(el("p", error.message, "muted"));
    return;
  }
  if (request !== state.runRequest || id !== byId("run").value) return;
  state.builds = content.chunk_builds;
  renderMarkdown(content.markdown, byId("markdown-preview"));
  byId("markdown-source").textContent = content.markdown;
  byId("toggle-source").textContent = "查看源文";
  byId("toggle-source").disabled = false;
  options(byId("chunk-build"), state.builds.map(build => ({id: build.id,
    label: build.chunker_version + " · " + build.chunk_count + " 个 Chunk · " + build.id.slice(0, 8)})), null, "暂无 ChunkBuild");
  await showChunks(0);
}

function resultCard(title, details, text) {
  const card = el("article", null, "result");
  card.append(el("h3", title), el("p", details, "muted"));
  if (text) {
    const preview = el("div", null, "markdown");
    renderMarkdown(text, preview);
    card.append(preview);
  }
  return card;
}

async function showChunks(offset) {
  const request = ++state.chunkRequest;
  const run = byId("run").value, build = byId("chunk-build").value;
  const response = run && build ? await api("/processing-runs/" + run + "/chunk-builds/" + build
    + "/chunks?offset=" + offset + "&limit=" + chunkPageSize) : {items: [], total: 0};
  if (request !== state.chunkRequest || run !== byId("run").value || build !== byId("chunk-build").value) return false;
  state.offset = offset;
  for (const button of chunkPageButtons) {
    button.disabled = button.dataset.chunkPage === "-1" ? offset === 0 : offset + chunkPageSize >= response.total;
  }
  const range = response.total ? (offset + 1) + "–" + Math.min(offset + chunkPageSize, response.total)
    + " / " + response.total : "";
  byId("chunk-meta").textContent = range || "创建向量索引后可查看生成的 Chunk。";
  byId("chunk-meta-bottom").textContent = range;
  byId("chunk-paging-footer").hidden = !response.total;
  byId("chunks").replaceChildren(...response.items.map(chunk => resultCard("Chunk " + chunk.chunk_index,
    (chunk.heading_path || []).join(" / ") + " · 行 " + chunk.source_start_line + "–" + chunk.source_end_line, chunk.chunk_text)));
  return true;
}

function resetCompatibility() {
  state.compatibility = null;
  byId("check-index").disabled = !isActiveKb() || !state.embedding?.binding || !byId("index-run").value
    || isPending(state.embedding.rebuild);
  byId("build-index").disabled = true;
  byId("build-index").textContent = "创建索引";
  byId("compatibility").textContent = "";
}

function boundReranker() {
  const current = state.embedding?.binding;
  if (!current) return null;
  const embedding = state.models.find(item => item.purpose === "embedding" &&
    item.provider === current.provider && item.model === current.model);
  return state.models.find(item => item.purpose === "reranker" && item.enabled &&
    item.provider === current.provider && item.model === embedding?.paired_reranker) || null;
}

function renderBindings() {
  const current = state.embedding?.binding;
  const indexed = state.embedding?.indexed_documents || 0;
  const rebuild = state.embedding?.rebuild;
  const pending = isPending(rebuild);
  const selection = embeddingChoice?.();
  const target = state.models.find(item => item.purpose === "embedding" &&
    item.provider === selection?.provider && item.model === selection?.model);
  const setButton = byId("set-embedding");
  setButton.textContent = indexed ? "更换模型并重建索引" : current ? "更新绑定" : "绑定 Embedding";
  setButton.disabled = !isActiveKb() || !state.embedding || !target || state.settingEmbedding || pending
    || target.fingerprint === current?.fingerprint;
  byId("kb-embedding").textContent = current ? "Embedding " + modelLabel(current) : "尚未绑定 Embedding";
  byId("index-binding").textContent = current ? "当前绑定 " + modelLabel(current) + " · " + indexed + " 份已索引文档"
    : "请选择本知识库的 Embedding 模型。";
  const progress = byId("rebuild-progress"), details = byId("rebuild-details");
  progress.hidden = !pending;
  progress.max = rebuild?.total_chunks || 1;
  progress.value = rebuild?.completed_chunks || 0;
  details.hidden = !rebuild;
  details.textContent = rebuild ? ["整库重建", label(rebuild.status), modelLabel(rebuild.target),
    rebuild.completed_chunks + "/" + rebuild.total_chunks + " 个 Chunk",
    pending ? "查询继续使用当前绑定" : null,
    apiErrors[rebuild.error_code] || rebuild.error_code].filter(Boolean).join(" · ") : "";
  const ranker = boundReranker();
  byId("search-binding").textContent = current ? "知识库绑定 " + modelLabel(current)
    + (ranker ? " · 配对 Reranker " + ranker.model : "")
    + (!indexed ? " · 暂无可检索的索引" : "")
    : "此知识库尚无可检索的索引。";
  byId("search-button").disabled = !isActiveKb() || !current || !indexed;
  const toggle = byId("use-rerank");
  toggle.disabled = !isActiveKb() || !ranker || !indexed;
  if (toggle.disabled) toggle.checked = false;
  byId("reranking-model").hidden = !toggle.checked;
  byId("paired-reranker").textContent = ranker ? modelLabel(ranker) + " · " + label(ranker.status)
    + (ranker.error ? " · " + ranker.error : "") : "没有启用的配对 Reranker";
  byId("verify-reranker").disabled = toggle.disabled;
}

function indexPayload() {
  const runId = byId("index-run").value;
  if (!isActiveKb() || !state.embedding?.binding || !runId) throw new Error("请选择启用的知识库和已完成任务，并绑定 Embedding");
  return {run_id: runId};
}

async function refreshEmbeddingProgress() {
  const kb = byId("kb").value;
  state.embeddingRefreshing = true;
  try {
    const result = await api("/knowledge-bases/" + kb + "/embedding");
    if (kb !== byId("kb").value) return;
    if (!isPending(result.rebuild)) {
      await refreshLibrary();
      return;
    }
    state.embedding = result;
    renderBindings();
  } finally { state.embeddingRefreshing = false; }
}

function renderJob(job) {
  const progress = byId("index-progress");
  progress.hidden = job.total_chunks === 0;
  progress.max = job.total_chunks || 1;
  progress.value = job.completed_chunks;
  byId("index-details").textContent = [label(job.status), label(job.phase), modelLabel(job.config),
    job.total_chunks ? job.completed_chunks + "/" + job.total_chunks : null, job.error_code].filter(Boolean).join(" · ");
}

async function pollIndex(jobId, kb) {
  state.polledJob = jobId;
  try {
    while (state.polledJob === jobId && kb === byId("kb").value) {
      const job = await api("/vector-index-jobs/" + jobId);
      if (state.polledJob !== jobId || kb !== byId("kb").value) return;
      renderJob(job);
      if (job.status === "failed") return;
      if (job.status === "completed") { await refreshLibrary(); return; }
      await delay(2000);
    }
  } finally {
    if (state.polledJob === jobId) state.polledJob = null;
  }
}

async function upload(form) {
  const kb = byId("kb").value, config = captionChoice?.();
  if (!isActiveKb() || !config) throw new Error("请选择启用的知识库和 Caption 模型");
  const data = new FormData(form);
  data.set("kb_id", kb);
  data.set("vlm_config", JSON.stringify({...config, concurrency: Number(byId("caption-concurrency").value),
    retries: Number(byId("caption-retries").value)}));
  const bar = byId("upload-progress");
  bar.value = 0;
  bar.hidden = false;
  const result = await new Promise((resolve, reject) => {
    const req = new XMLHttpRequest();
    req.open("POST", "/api/v1/documents/upload");
    req.responseType = "json";
    req.upload.onprogress = event => { if (event.lengthComputable) bar.value = event.loaded / event.total * 100; };
    req.onload = () => req.status === 201 ? resolve(req.response)
      : reject(new Error(JSON.stringify(req.response?.detail || "HTTP " + req.status)));
    req.onerror = () => reject(new Error("上传连接中断"));
    req.send(data);
  });
  bar.value = 100;
  return result.batch_id;
}

function renderHistory(page) {
  const rows = page.items.map(run => {
    const row = el("tr"), title = el("td"), status = el("td"), cell = el("td");
    title.append(el("strong", run.document_title || "未命名文档 " + run.document_id.slice(0, 8)),
      el("div", run.id.slice(0, 8), "muted"));
    status.append(el("span", label(run.status)), el("div",
      "尝试 " + run.attempt_count + "/" + run.max_attempts, "muted"));
    const actions = el("div", null, "row-actions");
    actions.append(action("查看记录", () => openDocument(run.document_id, run.id)));
    if (run.can_retry) actions.append(action("重试", event => retryRun(run.id, event.currentTarget)));
    cell.append(actions);
    row.append(title, status, el("td", formatTime(run.created_at)), cell);
    return row;
  });
  byId("history-rows").replaceChildren(...rows);
  byId("history-prev").disabled = page.offset === 0;
  byId("history-next").disabled = page.offset + page.limit >= page.total;
  byId("history-page").textContent = page.total ? (page.offset + 1) + "–"
    + Math.min(page.offset + page.limit, page.total) + " / " + page.total + " 条记录" : "没有符合条件的处理记录。";
}

async function refreshHistory(offset = state.historyOffset) {
  const request = ++state.historyRequest;
  state.historyLoading = true;
  const query = new URLSearchParams({limit: historyPageSize, offset});
  const kb = currentKb(), status = byId("history-status").value;
  if (kb && byId("history-scope").value === "kb") query.set("kb_id", kb.id);
  if (status) query.set("status", status);
  try {
    const page = await api("/processing-runs?" + query);
    if (request !== state.historyRequest) return;
    if (offset && !page.items.length) {
      return await refreshHistory(Math.max(0, Math.ceil(page.total / historyPageSize) - 1) * historyPageSize);
    }
    state.historyOffset = offset;
    const signature = JSON.stringify(page);
    if (state.historySignature !== signature) {
      renderHistory(page);
      state.historySignature = signature;
    }
  } finally {
    if (request === state.historyRequest) state.historyLoading = false;
  }
}

async function retryRun(id, button) {
  if (state.retrying.has(id)) return;
  state.retrying.add(id);
  button.disabled = true;
  try {
    const result = await api("/processing-runs/" + id + "/retry", {});
    notify(result.already_queued ? "该记录已在队列中" : "已从断点重新排队");
    if (!byId("processing").hidden && byId("history-status").value) byId("history-status").value = "";
    await Promise.all([
      refreshHistory(0),
      byId("run").value === id ? refreshRuns(id) : Promise.resolve()
    ]);
  } finally {
    state.retrying.delete(id);
    button.disabled = false;
  }
}

function renderResults(data) {
  byId("search-meta").textContent = data.candidate_count + " 个候选 · " + data.matches.length + " 条结果";
  byId("search-results").replaceChildren(...data.matches.map(item => {
    const heading = (item.heading_path || []).join(" / ");
    const document = state.docs.find(doc => doc.id === item.document_id);
    const metrics = ["COSINE " + item.vector_score.toFixed(5), "原始排名 " + item.vector_rank,
      item.rerank_score == null ? null : "Rerank " + item.rerank_score.toFixed(5)].filter(Boolean);
    return resultCard("第 " + item.rank + " 名 · " + (heading || "Chunk " + item.chunk_index),
      metrics.concat(document?.title || item.document_id, "行 " + item.source_start_line + "–" + item.source_end_line,
        "Chunk " + item.chunk_index).join(" · "), item.text);
  }));
}

window.addEventListener("hashchange", () => {
  activateView();
  if (!byId("processing").hidden) refreshHistory().catch(error => notify(error.message, true));
});
activateView();
bind("kb", "change", async () => {
  state.outsideDocument = null;
  byId("search-results").replaceChildren();
  byId("search-meta").textContent = "";
  await Promise.all([refreshLibrary(), byId("processing").hidden ? Promise.resolve() : refreshHistory(0)]);
});
bind("refresh-kb", "click", () => loadKnowledgeBases());
bind("create-kb", "submit", async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const fields = new FormData(form);
  button.disabled = true;
  try {
    const created = await api("/knowledge-bases", {name: fields.get("name").trim(), description: fields.get("description").trim() || null});
    form.reset();
    await loadKnowledgeBases(created.id);
    notify("知识库已创建");
  } finally { button.disabled = false; }
});
bind("edit-kb", "click", () => { if (currentKb()) editKnowledgeBase(currentKb()); });
bind("delete-kb", "click", async event => {
  const kb = currentKb(), button = event.currentTarget;
  if (!kb || !window.confirm("确认删除「" + kb.name + "」？该知识库和它的索引记录会删除，原始 PDF 和处理记录会保留。")) return;
  button.disabled = true;
  try {
    await api("/knowledge-bases/" + kb.id, undefined, "DELETE");
    await loadKnowledgeBases();
    notify("知识库已删除");
  } finally { button.disabled = false; }
});
bindDialog("edit-kb-form", (form, fields) => api("/knowledge-bases/" + form.dataset.kbId, {
  name: fields.get("name").trim(), description: fields.get("description").trim() || null,
  status: fields.get("status")
}, "PATCH"), () => loadKnowledgeBases(), "知识库已更新");
bindDialog("edit-document-form", (form, fields) => api("/documents/" + form.dataset.documentId, {
  title: fields.get("title").trim() || null, doi: fields.get("doi").trim() || null,
  language: fields.get("language").trim() || null, document_type: fields.get("document_type").trim(),
  page_count: fields.get("page_count") ? Number(fields.get("page_count")) : null
}, "PATCH"), async updated => {
  if (state.outsideDocument?.id === updated.id) state.outsideDocument = updated;
  await refreshLibrary();
}, "文档已更新");
bind("add-existing", "click", openAttachDialog);
bind("attach-search", "input", renderAttachChoices);
bindDialog("attach-form", form => api("/knowledge-bases/" + form.dataset.kbId + "/documents/"
  + byId("attach-document").value, undefined, "PUT"), refreshLibrary, "文档已加入知识库");
for (const button of document.querySelectorAll("[data-close-dialog]")) {
  button.addEventListener("click", () => button.closest("dialog").close());
}
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.addEventListener("cancel", event => { if (dialog.dataset.saving) event.preventDefault(); });
}
bind("add-pdf", "click", () => {
  location.hash = "processing";
  activateView();
  byId("pdfs").focus();
});
bind("upload-form", "submit", async event => {
  event.preventDefault();
  if (state.uploading) return;
  state.uploading = true;
  renderKnowledgeBase();
  try {
    const batch = await upload(event.currentTarget);
    byId("pdfs").value = "";
    notify("已提交批次 " + batch.slice(0, 8));
    byId("history-status").value = "";
    await Promise.all([refreshLibrary(), refreshHistory(0)]);
  } finally {
    state.uploading = false;
    renderKnowledgeBase();
  }
});
bind("history-scope", "change", () => refreshHistory(0));
bind("history-status", "change", () => refreshHistory(0));
bind("refresh-history", "click", () => refreshHistory());
bind("history-prev", "click", () => refreshHistory(Math.max(0, state.historyOffset - historyPageSize)));
bind("history-next", "click", () => refreshHistory(state.historyOffset + historyPageSize));
bind("document", "change", () => refreshRuns());
bind("refresh-run", "click", () => refreshRuns());
bind("retry-run", "click", event => retryRun(byId("run").value, event.currentTarget));
bind("run", "change", async () => {
  if (state.runs.find(run => run.id === byId("run").value)?.status === "completed") {
    byId("index-run").value = byId("run").value;
    resetCompatibility();
  }
  await showRun();
});
bind("toggle-source", "click", () => {
  const raw = byId("markdown-source");
  raw.hidden = !raw.hidden;
  byId("markdown-preview").hidden = !raw.hidden;
  byId("toggle-source").textContent = raw.hidden ? "查看源文" : "显示预览";
});
bind("chunk-build", "change", () => showChunks(0));
for (const button of chunkPageButtons) {
  bind(button.id, "click", async () => {
    const changed = await showChunks(state.offset + Number(button.dataset.chunkPage) * chunkPageSize);
    if (changed && button.hasAttribute("data-scroll-to-chunks")) {
      const heading = byId("chunk-heading");
      heading.scrollIntoView({block: "start"});
      heading.focus({preventScroll: true});
    }
  });
}
bind("index-run", "change", resetCompatibility);
bind("set-embedding", "click", async () => {
  const selected = embeddingChoice?.(), kb = currentKb();
  if (!selected || !kb || byId("set-embedding").disabled) return;
  const documents = state.embedding.indexed_documents;
  if (documents && !window.confirm("用所选 Embedding 重建「" + kb.name + "」的 " + documents
      + " 份已索引文档？重建全部完成后才会切换查询模型。")) return;
  state.settingEmbedding = true;
  renderBindings();
  try {
    const endpoint = "/knowledge-bases/" + kb.id + "/embedding";
    if (documents) await api(endpoint + "/rebuild", selected);
    else await api(endpoint, selected, "PUT");
    notify(documents ? "整库重建已排队" : "知识库 Embedding 已绑定");
    if (kb.id === byId("kb").value) await refreshLibrary();
  } finally {
    state.settingEmbedding = false;
    renderBindings();
  }
});
bind("check-index", "click", async () => {
  resetCompatibility();
  const payload = indexPayload(), kb = byId("kb").value;
  const result = await api("/knowledge-bases/" + kb + "/vector-indexes/compatibility", payload);
  if (kb !== byId("kb").value || payload.run_id !== byId("index-run").value || byId("check-index").disabled) return;
  state.compatibility = result;
  byId("compatibility").textContent = ({
    compatible: "配置兼容，可复用 " + (result.index?.chunk_count || 0) + " 个已索引 Chunk。",
    ready_to_index: "可以创建索引。",
    rebuild_required: "模型配置不同，请在知识库 Embedding 设置中发起整库重建。",
    kb_model_conflict: "该知识库的索引模型配置不同。"
  })[result.state];
  byId("build-index").disabled = !["compatible", "ready_to_index"].includes(result.state);
  byId("build-index").textContent = result.state === "compatible" ? "复用现有索引" : "创建索引";
});
bind("build-index", "click", async () => {
  if (!state.compatibility) return;
  const payload = indexPayload(), kb = byId("kb").value;
  byId("build-index").disabled = true;
  byId("index-details").textContent = "正在提交索引任务…";
  try {
    const result = await api("/knowledge-bases/" + kb + "/vector-index-jobs", payload);
    if (result.result === "ALREADY_INDEXED") {
      byId("index-details").textContent = "已复用现有索引 · " + result.index.chunk_count + " 个 Chunk";
    } else await pollIndex(result.job.id, kb);
  } finally { resetCompatibility(); }
});
bind("use-rerank", "change", renderBindings);
bind("verify-reranker", "click", async () => {
  const ranker = boundReranker();
  if (!ranker) return;
  byId("verify-reranker").disabled = true;
  byId("paired-reranker").textContent = "正在验证 " + modelLabel(ranker) + "…";
  try {
    const {provider, model} = ranker;
    const result = await api("/models/probe", {purpose: "reranker", provider, model});
    Object.assign(ranker, result);
  } finally { renderBindings(); }
});
bind("search-form", "submit", async event => {
  event.preventDefault();
  const kb = byId("kb").value, button = byId("search-button");
  if (button.disabled) return;
  button.disabled = true;
  try {
    const ranker = byId("use-rerank").checked ? boundReranker() : null;
    const data = await api("/knowledge-bases/" + kb + "/search", {
      query: byId("query").value,
      reranker: ranker ? {provider: ranker.provider, model: ranker.model} : null,
      candidate_top_k: Number(byId("candidate-k").value), final_top_k: Number(byId("final-k").value)
    });
    if (ranker && data.matches.some(item => item.rerank_score != null)) {
      ranker.status = "verified";
      ranker.error = null;
    }
    if (kb === byId("kb").value) renderResults(data);
  } finally { renderBindings(); }
});

async function initialize() {
  const health = await fetch("/health").then(response => response.json());
  byId("system-health").textContent = health.processing_execution_mode === "durable" ? "服务在线 · Durable" : "服务在线";
  state.models = (await api("/models")).models;
  captionChoice = picker("caption-model", "vlm_caption", () => {
    byId("upload-summary").textContent = "Caption 使用 " + modelLabel(captionChoice?.()) + "，提交后固定到任务。";
  });
  byId("upload-summary").textContent = "Caption 使用 " + modelLabel(captionChoice()) + "，提交后固定到任务。";
  embeddingChoice = picker("embedding-model", "embedding", renderBindings);
  await loadKnowledgeBases();
  if (!byId("processing").hidden) await refreshHistory();
}

initialize().catch(error => notify(error.message, true));

window.setInterval(() => {
  if (document.hidden) return;
  if (!byId("processing").hidden && !state.historyLoading) refreshHistory().catch(() => {});
  if (!byId("documents").hidden && isPending(state.currentRun)) {
    refreshRuns(state.currentRun.id).catch(() => {});
  }
  if (isPending(state.embedding?.rebuild) && !state.embeddingRefreshing) {
    refreshEmbeddingProgress().catch(() => {});
  }
}, 5000);

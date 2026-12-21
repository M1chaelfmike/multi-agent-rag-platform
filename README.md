# Multi-Agent RAG Platform

**CDP v5.2.4 · 复杂文档知识问答与多智能体分析**

一个问题从提交到交付，会留下哪些可以核对的记录？在 CDP 工作台，可以从答案中的引用反查原文，从原文追到检索排名和文档版本，再查看哪个节点或智能体使用了这条证据。

系统基于 FastAPI、LangGraph、PostgreSQL、Milvus 和 React 构建，提供两种执行方式。它们共用资料权限、检索服务和交付接口，区别在于谁决定下一步做什么。

| | 知识问答 · Workflow | 多智能体分析 · Multi-Agent |
| --- | --- | --- |
| 适用问题 | 一份报告给出了什么结论？原文在哪里？ | 两份报告能否支持同一项比较？缺什么数据？ |
| 路径 | 预先定义的条件图，界面归纳为六个节点 | 主控根据取证结果，逐步决定调用工具、委派任务或结束 |
| 关键中间结果 | 实际查询、候选排名、证据编号、草稿、校验结果 | 任务依赖、各分支证据、缺口、计算依据及汇合结果 |
| 重点检查 | 答案是否使用了正确的原文 | 不同来源是否齐全、指标是否可比、计算能否复核 |

[从请求开始](#一次请求如何进入系统) · [Workflow](#workflow) · [Multi-Agent](#multi-agent) · [答案交付](#答案如何交付) · [本地运行](#在独立环境启动) · [测试](#开发与测试)

## 用同一组资料看懂两条路径

下面两份虚构月报贯穿全文。可直接阅读示例，也可在配置好服务后，将两行正文分别保存为 Markdown 文件，上传到同一知识库，等待处理及索引发布完成。测试时手选这两份文档，并使用严格依赖资料的回答策略。

| 文件 | 正文 |
| --- | --- |
| `april.md` | 示例公司经营月报。2025年4月营业收入为 630 万元。 |
| `may.md` | 示例公司经营月报。2025年5月营业收入为 750 万元，营业利润为 90 万元。 |

| 在工作台输入的问题 | 预期结果 | 可以怎样检查 |
| --- | --- | --- |
| **Workflow**　示例公司 2025 年 5 月营业收入是多少？请引用原文。 | 750 万元 | 打开引用，应定位到五月的营业收入，不能把利润 90 万元当成收入。 |
| **Multi-Agent**　比较示例公司 2025 年 4、5 月营业收入，计算 5 月环比变化，分别引用两份月报。 | 增长约 19.05% | 核对两份报告、两个操作数，以及四月作为分母的计算过程。 |
| **Multi-Agent**　改为比较这两个月的营业利润。能计算环比吗？ | 五月为 90 万元，四月未披露，无法计算 | 检查补查结果和最终回答，不能用四月营业收入替代利润或把缺失值记为零。 |

这些是可复核的示例和预期结果。实际路由、候选排序及回答受模型与配置影响，调用外部服务可能产生费用。

## 一次请求如何进入系统

### 文档先成为可检索的证据

[文档 Worker](app/services/document_update_worker.py) 处理 PDF 或 Markdown。PDF 由外部 MinerU 服务解析，图片可交给视觉模型生成图注。CDP 保存版本化的 Markdown，使用 [Native V2](app/services/chunking/registry.py) 切分，构建向量与词项检索所需的数据，再由[索引版本服务](app/services/index_versions.py)校验并切换活动版本。

文档原件、切分结果和索引各自有独立标识。文档可以关联多个知识库。AI 标题、描述和关键词帮助用户或系统选择资料，**具体的金额、结论和引用仍要回到文档证据核对**。

### 两种模式共用一次运行的入口

1. **选择资料。** [资料选择器](frontend/src/features/workflow/SourcePicker.tsx)支持自动选源、限定知识库和手选文档。自动模式可参考元数据，手选文档限定了本次可用的文档集合，最多可选 8 份。选择范围仍受当前用户权限约束。
2. **提交与预检。** 工作台向 `POST /api/v1/workflows/runs` 提交问题、资料范围、方案及临时参数，并通过 `Idempotency-Key` 携带请求标识。[Store.enqueue](app/services/workflow/store.py) 检查重复提交。同一用户用同一键提交相同请求会得到已有回执，换了请求内容则会被拒绝。
3. **建立运行记录。** 预检通过后，服务端保存问题、有效配置快照及排队事件。接口返回 HTTP 202 和 `run_id`、`status`、`last_seq`、`graph_version`。此时客户端拿到的是运行回执。
4. **执行分流。** [API 入口](app/api/workflows.py)在事务提交后把新运行交给可用的[执行宿主](app/services/workflow/host.py)。宿主随 FastAPI 进程运行，按快照中的图版本选择执行逻辑。文档 Worker 独立处理文件与索引任务。

两种模式都用 `run_id` 串联同一次运行的各类记录。可从[请求与返回契约](app/schemas/workflow.py)和[前端 API 定义](frontend/src/api/workflows.ts)对照字段。

## Workflow

以“五月营业收入是多少”为例。固定图预先定义可走的路径，节点执行后返回下一步。界面的六个节点归纳了多项底层操作。LangGraph 的 `Control` 只携带 `next_node` 和 `round_no`，本次问题、候选、证据及草稿由当前运行对象管理。

```mermaid
flowchart TD
    A["01 意图识别与路由"] -->|文档问题| B["02 问题改写"]
    A -->|其他意图| X["系统查询、直接回答或澄清"]
    B --> C["03 知识检索"]
    C --> D["04 重排与上下文"]
    D --> E{"05 证据是否支持回答"}
    E -->|支持| G["生成带引用的草稿"]
    E -->|缺少依据| I["按策略说明缺口或回退"]
    G --> V{"06 答案校验"}
    V -->|允许修正且还有轮次| G
    V -->|通过| Y["复核并交付"]
    V -->|未通过且停止修正| N["记录校验失败"]
```

图中展示独立评估路径。配置也允许在生成阶段评估证据。改写和重排可分别关闭。实际条件边见 [Workflow.graph 与 Workflow.rag](app/services/workflow/graph.py)。

| 节点 | 输入如何变化 | 月报示例中最值得检查的内容 |
| --- | --- | --- |
| 01 意图识别 | 原问和资料范围形成意图与路由 | “2025 年 5 月”限定报告期间，不能当成文件上传时间。 |
| 02 问题改写 | 原问按配置生成一组检索查询 | 改写后是否保留公司、月份和“营业收入”？ |
| 03 知识检索 | 查询在授权范围内产生候选 Chunk，可采用向量、词项或混合检索 | 五月报告是否进入候选？哪一路召回了它？ |
| 04 重排与上下文 | 候选经融合和可选重排后，在预算内保留核心块、补充邻块并登记证据 | “营业收入为 750 万元”是否实际进入上下文？ |
| 05 答案生成 | 生成前检查 `allowed_refs` 非空，且只含本次登记的证据编号，再生成草稿 | 草稿中的数字是否与所引段落一致？ |
| 06 答案校验 | 检查引用和必要的语义条件，按策略接受、修正或停止 | 引用是否属于本次允许使用的证据？修正后是否再次校验？ |

**候选命中、进入上下文和被答案引用是三个不同的结果。** 例如，检索可能同时召回两份月报，但五月问答只需引用其中一份。要找出某条证据在哪一步丢失，可依次查看[检索节点](app/services/workflow/nodes/retrieval.py)、[上下文构建](app/services/workflow/algorithms/context.py)、[生成与校验节点](app/services/workflow/nodes/answers.py)及[引用校验](app/services/workflow/policies/verification.py)。

## Multi-Agent

对于“五月营业收入环比增长多少”，主控需要先得到两期可比较的数据。系统固定三个业务角色，运行时可以为同一角色创建多个任务。下图是一种可能的执行计划。

```mermaid
flowchart TD
    O["Orchestrator · 确定比较目标"] --> R1["Research · 四月月报"]
    O --> R2["Research · 五月月报"]
    R1 --> J{"主控汇合证据并检查缺口"}
    R2 --> J
    J -->|缺项且可继续| Q["针对缺项补查"]
    Q --> J
    J -->|关键项仍缺失| M["说明已知事实与缺口"]
    J -->|两期收入齐备| C["Analysis · 核对期间和操作数"]
    C --> F["主控汇总计算结果和双来源引用"]
```

### 主控如何决定调用函数

[主控决策契约](app/services/workflow/agents/decisions.py)用 `action` 区分四种动作。模型提出下一步，应用验证结构、作用范围与参数，再由代码执行。这里的 Function Calling 指应用层的工具调用协议，不要求供应商提供原生工具调用接口。以下 JSON 展示的是一种可能的决策序列，省略了服务端上下文。

| 动作 | 执行含义 |
| --- | --- |
| `CALL_TOOL` | 使用允许的工具选择文档，或查询知识库、文档、任务及模型等授权信息 |
| `DELEGATE` | 把一个或多个目标委派给 Research 或 Analysis |
| `CLARIFY` | 指出仍需用户确认的问题 |
| `FINISH` | 提交拟交付的回答，进入后续检查 |

例如，自动选源时主控可以提出以下工具调用。

```json
{
  "action": "CALL_TOOL",
  "tool": "select_documents",
  "arguments": {
    "keywords": ["示例公司", "经营月报"],
    "limit": 2
  }
}
```

`limit` 约束返回数量。能否完成比较还要看返回资料是否分别覆盖四月和五月。[工具层](app/services/workflow/tools.py)在授权范围内解析资料。假设服务器为两份月报分配了临时文档标识 `d1` 和 `d2`，主控就可以提出并行委派。

```json
{
  "action": "DELEGATE",
  "tasks": [
    {"role": "research", "documents": ["d1"], "goal": "提取四月营业收入、单位和原文依据"},
    {"role": "research", "documents": ["d2"], "goal": "提取五月营业收入、单位和原文依据"}
  ]
}
```

### 两条分支怎样汇合

1. [Orchestrator](app/services/workflow/agents/orchestrator.py) 通过 LangGraph 的 `Send` 派发任务。本例中每个 Research 任务限定一份文档。两条分支可并行执行，完成先后不能用来判断月份。
2. [Research](app/services/workflow/agents/specialists.py) 返回检索结果、证据编号和缺口。主控按任务依赖汇合结果。文档标识 `d1`、任务标识和引用编号 `[1]` 分别描述搜索范围、执行关系和原文依据。
3. 委派 Analysis 时，任务必须带有 `depends_on` 和 `refs`。例如，若两次取证任务为 `r1`、`r2`，有效证据为 `[1]`、`[2]`，分析任务就可以沿这两组标识核对操作数及其来源。
4. 示例月报将期间、指标和金额写在同一句中，便于逐项核对。[受控计算](app/services/workflow/agents/specialist_math.py)核对两期收入后，按 `(750 − 630) ÷ 630 × 100%` 得到约 **19.05%**。最终回答应分别指出两期金额和来源。把问题换成利润时，四月操作数缺失，无法用同一公式得到可信结果。
5. 补查和重新规划受[执行预算](app/services/workflow/agents/execution.py)与取消状态约束。工作台通过[任务图](frontend/src/features/workflow/AgentFlow.tsx)和[节点详情](frontend/src/features/workflow/AgentNodeDialog.tsx)展示任务关系、输入、工具结果及证据。

例如，当 `r1` 与 `r2` 都已完成、证据编号已经登记时，分析委派可写成以下形式。实际编号由本次运行决定。

```json
{
  "action": "DELEGATE",
  "tasks": [
    {
      "role": "analysis",
      "goal": "核对两期收入和单位，以四月为基期计算五月环比变化",
      "depends_on": ["r1", "r2"],
      "refs": [1, 2]
    }
  ]
}
```

## 答案如何交付

一份便于核查的示例回答可以这样写。

> 示例公司 2025 年 4 月营业收入为 630 万元 [1]，5 月为 750 万元 [2]。5 月比 4 月增加 120 万元，环比增长约 **19.05%**。计算过程为 (750 − 630) ÷ 630 × 100%。

两条引用分别支持原始金额。增长率由这两个金额计算得到，核查时还需要检查月份、单位和分母。

工作台把**执行进度、正式结果和原文引用**分开读取。用户看到模型输出的第一段文字时，后端可能仍在处理校验、修正或补查。

```mermaid
sequenceDiagram
    participant UI as 工作台
    participant API as 工作台 API
    participant H as 执行宿主
    participant DB as PostgreSQL
    UI->>API: 提交问题与幂等键
    API->>DB: 保存运行快照和排队事件
    API->>H: 提交新运行
    API-->>UI: HTTP 202 与 run_id
    UI->>API: 订阅运行事件
    loop 节点执行期间
        H->>DB: 记录节点结果、证据与事件
        API-->>UI: SSE 进度或草稿增量
    end
    H->>DB: 复核后记录最终状态与结果
    API-->>UI: 终态事件
    UI->>API: 按 run_id 读取运行详情
    API-->>UI: 授权后的结果与用量
    UI->>API: 按 run_id 和引用编号查看依据
    API-->>UI: 授权后的原文及定位范围
```

### 从流式草稿到正式结果

- **看进度。** [Journal](app/services/workflow/journal.py) 持久化节点状态和事件，SSE 只读取已提交的事件。[前端订阅逻辑](frontend/src/features/workflow/events.ts)按 `seq` 去重并续读。游标失效或序列出现缺口时，重新读取运行详情恢复视图。
- **确定交付哪一稿。** 在固定 Workflow 的 RAG 路径中，[Runtime.deliver](app/services/workflow/runtime.py) 用 `answer_execution_id` 指向获接受的生成记录。[History.detail](app/services/workflow/history.py) 按运行、执行标识及轮次取回对应草稿。早期草稿可用于理解修正过程。
- **复核可用性。** 走过检索路径的 Workflow 会在交付前复核资源。多智能体主控交付带引用结果时，还会通过 `History.verify_current` 检查原件版本和索引发布状态。两条路径都要经过授权检查。
- **读取多智能体结果。** [主控](app/services/workflow/agents/orchestrator.py) 将 `kind`（`answer` 或 `clarify`）、`answer`、`refs` 和 `answer_status` 直接写入 `result`。历史详情经授权后直接返回这份结果，无需按固定图的草稿指针重建回答。
- **判断结果。** `run.completed` 表示流程已结束。客户端还要检查详情中的 `source`、`result.kind` 及适用的 `answer_status`。例如 `verification_failed` 表示草稿未通过校验，`partial` 提醒读者存在未覆盖的部分，`INSUFFICIENT_EVIDENCE` 表示资料不足。技术失败和用户取消另有终态。

### 点击引用时如何定位原文

假设五月收入旁显示 `[2]`。服务端使用 **本次运行的 `run_id` 和 `ref=2`** 查找证据。这里的 2 既不指定 PDF 第 2 页，也不能跨运行复用。

| 数据 | 作用 |
| --- | --- |
| `document_id`、`source_version_id`、`markdown_id` | 确认原件与解析版本 |
| `build_id`、`chunk_id`、`index_version_id` | 确认切分构建、原文块与检索时使用的索引 |
| `provenance.ranks` | 追踪查询、召回通道及排名信息 |
| `provenance.chunk_ranges` | 映射被采用的原文区间，按 Unicode 码点使用左闭右开范围 `[start, end)` |

[History.citation](app/services/workflow/history.py) 重新检查当前访问权限，再按历史构建取回原文和合并片段，校验区间。页码和标题路径依赖文档元数据。已发布新索引后，历史引用仍指向原运行所用的构建，前提是相关历史资源仍可用且当前用户仍有权查看。

### 对照接口与数据表

以下路径共用前缀 `/api/v1/workflows`。接口定义见[后端路由](app/api/workflows.py)，对应页面见[运行详情](frontend/src/features/workflow/RunDetails.tsx)。

| 请求 | 用途 |
| --- | --- |
| `POST /validate`、`POST /runs` | 预检方案、提交运行 |
| `GET /runs/{run_id}/events?after={seq}` | 读取指定序号之后的 SSE 事件 |
| `GET /runs/{run_id}/nodes/{execution_id}` | 检查某次节点执行的输入和输出 |
| `GET /runs/{run_id}` | 读取正式结果、配置快照与调用用量 |
| `GET /runs/{run_id}/evidence/{ref}` | 查看引用对应的原文和定位信息 |
| `POST /runs/{run_id}/cancel` | 请求取消运行 |

[工作台数据表](alembic/versions/20261219_0043_workflow.py)将可复用配置保存在 `v5_workflow_schemes`，把每次运行的快照和状态保存在 `v5_workflow_runs`。沿同一个 `run_id` 可以关联 `v5_workflow_node_executions`、`v5_workflow_events` 和 `v5_workflow_evidence`，分别回答“执行了什么”“何时发生”和“依据在哪里”。

## 使用边界

- [文档访问控制](app/services/document_access.py)与[模型外发检查](app/services/model_egress.py)分别约束可读取的资料和允许发送给外部模型的内容。系统设置和模型中心由超级管理员管理。
- [结构化输出重试](app/services/workflow/output_retry.py)只覆盖允许恢复的部分格式错误。一次符合条件的模型调用最多额外请求一次，整次运行共享两次额外请求额度。答案内容有误时的修正轮次由另一项策略控制。
- 检索命中、引用可定位、计算可复核是不同的检查。原图识别错误、续表不完整或检索漏掉必要段落时，模型仍可能给出错误结论。应结合原文判断答案是否成立。

## 运行环境

| 组件 | 用途 |
| --- | --- |
| Nginx、React、TypeScript、MUI、Vite | HTTPS 入口、工作台与前端构建 |
| FastAPI、LangGraph、Python Worker | API、两种问答模式、独立文档任务 |
| PostgreSQL 17、SQLAlchemy、asyncpg、Alembic | 权限、配置、任务、版本和运行记录 |
| MinIO、Milvus、etcd | 对象存储、向量检索及相关元数据管理 |
| MinerU、模型服务 | 按需提供 PDF 解析、视觉理解、向量嵌入、重排和语言模型推理 |

使用支持 Linux 容器、BuildKit 和 Compose v2 的 Docker 环境。本地开发使用 Python 3.11、Node.js 22.12 或更高版本及 npm。源码包含离线分词器，模型权重、业务数据和访问凭据需自行准备。

## 在独立环境启动

### 1. 准备基础服务

以下 Bash 命令在仓库根目录、同一个终端中执行，仅适用于新建的独立环境。先确认网络、子网、端口、项目名、镜像标签与现有环境无冲突。生产部署应固定已验证的基础镜像摘要。

在仓库外准备两个受保护的单行口令文件，分别用于数据库引导和首次账号初始化。初始账号口令为 12 至 256 个字符。将下方两个示例路径替换为真实绝对路径。检查不通过时请先修正路径。

```bash
export BOOTSTRAP_PASSWORD_FILE=/absolute/path/to/bootstrap-password
export INITIAL_PASSWORD_FILE=/absolute/path/to/initial-password
test -r "$BOOTSTRAP_PASSWORD_FILE" && test -r "$INITIAL_PASSWORD_FILE" && echo "Password files readable"
```

[应用 Compose 模板](deployment/release/compose.yaml)覆盖 PostgreSQL、API、Worker 和前端。下面的步骤先构建应用，再启动数据库。外部服务和模型在第 3 步配置。

```bash
export VERSION=5.2.4-local
export PG_IMAGE=pgvector/pgvector:pg17
export NODE_IMAGE=node:22-bookworm-slim
export NGINX_IMAGE=nginx:latest
export DB_NET=10.233.194.0/27
export INFRA_NETWORK=mycdp-services
export EDGE_PORT=38181
docker network create "$INFRA_NETWORK"
dc() { docker compose -p mycdp -f deployment/release/compose.yaml "$@"; }
dc config --quiet
dc build api frontend
dc up -d --wait postgres
```

### 2. 初始化空库和首次账号

仅在空库和新卷上执行一次。初始化会创建分权角色、生成 TLS 证书、绑定密钥并迁移数据库。任一命令失败时请先排查原因，避免重复初始化。

```bash
dc run --rm maintenance init
dc up -d --wait api worker frontend
dc exec -T api python -m app.services.initial_accounts initialize < "$INITIAL_PASSWORD_FILE"
dc exec -T api python -m app.services.initial_accounts status
dc ps
```

核对本地证书后打开 [本地工作台](https://127.0.0.1:38181/ui-v2/)，首次登录后逐一改密。日常启动可使用 `dc up -d --wait api worker frontend`。更换终端后需重新设置环境变量并定义 `dc`。

### 3. 接入存储、检索与模型服务

- 按使用场景另行提供 MinIO、Milvus、etcd、MinerU 和模型服务。外置数据库部署可参考[基础设施模板](deployment/release/infra.yaml)与[外部网络配置](deployment/release/external.yaml)。
- 用 `INFRA_NET`、`ALLOWED_TARGETS`、`PROBE_HOSTS`、`ALLOWED_BUCKETS` 和 `ALLOWED_DATABASES` 限定允许访问的网络与资源。
- 超级管理员在系统设置和模型中心配置连接、密钥、模型能力及默认绑定。运行时以数据库中的启用配置为准。确认文档可发布、检索服务可用，并核对模型的授权范围、数据外发策略与费用后，再开启工作台执行。

```bash
export CDP_PRODUCTION_WORKFLOW_EXECUTOR_ENABLED=1
dc up -d --wait --force-recreate api
```

### 已有环境升级

升级前先备份、停写并排空任务，在隔离副本核对数据库版本、角色和密钥。仅当现有版本为 0044 且满足[迁移前置条件](deployment/v5/maintenance.py)时，使用 `dc run --rm -e V5_RELEASE=approved-0044-to-0045 maintenance upgrade`。其他版本须先核对适用的迁移路径。

## 开发与测试

在独立 Python 虚拟环境中安装依赖，执行发布相关测试和迁移头检查。

```bash
python -m pip install -r requirements.txt pytest==9.2.0 pytest-asyncio==1.5.0
python -m pip check
python -m alembic heads
python -m pytest -q tests/test_v5_release.py tests/test_v5_release_target.py
```

研究多智能体行为可先阅读[主控测试](tests/test_s82_orchestrator.py)和[双报告验收用例](tests/test_s82_acceptance.py)。完整后端测试使用 `python -m pytest -q -rs`。部分集成测试依赖专用 PG17、独立网络和临时身份，缺少夹具时可能跳过或报错。工作台数据库准备逻辑见 [PG17 夹具](tests/s81_pg_fixture.py)。切分与嵌入集成测试另需独立回环数据库 `cdp_v5_s6_check`、迁移身份和 `DATABASE_URL`。

前端默认单测与工作台专项使用独立配置，需分别执行。

```bash
cd frontend
npm ci
npm run typecheck
npm run build
npm test -- --maxWorkers=1
npm test -- --config tests/unit/workflow/vitest.config.ts
npm run test:canonical-api
```

前端开发可在 `frontend` 中执行 `npm run dev`，使用 `CDP_DEV_API` 指向独立开发 API。安装 Playwright Chromium 后，设置 `CDP_TEST_URL` 指向隔离前端，执行 `npm run test:browser -- workflow.spec.ts`。所有测试仅使用隔离资源。

**已知测试限制**　部分旧上传接口用例仍预期已停用入口可用，部分浏览器用例仍使用旧切分策略的模拟数据。运行相关套件时应单独核对这些断言。

## 第三方资源与许可

Qwen/Qwen3-Embedding-0.6B 分词器保持原样，见[来源与摘要](app/services/chunking/assets/qwen3-embedding-0.6b/manifest.json)及 [Apache 2.0 许可](THIRD_PARTY/Qwen-Apache-2.0.txt)。另见[图标声明](frontend/src/assets/providers/LICENSE.txt)和[兼容控制台第三方许可](app/ui/vendor/)。这些许可分别适用于对应的第三方资源。本仓库尚未为 CDP 自身代码附带开源许可证。

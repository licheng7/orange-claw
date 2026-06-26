# Orange Claw 2

Orange Claw 2 是一个可本地运行、也可拆分部署的智能助理系统。它由 Agent、Gateway、Channel、Scheduler Worker、Conversation Worker 和 Post-turn Worker 组成：Agent 负责 DeepAgents/LangGraph 运行时、工具、记忆和用户 workspace；Gateway 负责会话入口、审计、附件、WebSocket/SSE 转发、评测、在线心跳和定时任务 API；Channel 承载 TUI 与浏览器 Web UI 客户端；Worker 进程负责后台调度、会话编排和对话后的记忆后处理。

本仓库是 Python monorepo，根目录 `pyproject.toml` 统一安装 `orange_agent`、`orange_gateway`、`orange_channel` 和 `orange_common`。

## 核心功能

- 多轮 Agent 对话：DeepAgents/LangGraph 运行核心对话，支持流式输出、取消、公开 trace、checkpoint 和可配置 graph 节点。
- 工具调用：按配置注册文档读写、Web 搜索/提取、长期记忆查看、历史记忆检索、定时任务、QuickJS 代码解释器和本地 execute 沙箱。
- DeepAgents SubAgent：默认启用内置 `general-purpose` 委派路径，并默认启用自定义 SubAgent registry；模板中内置 `document-reviewer` 示例。
- 用户 workspace：按 `user_id` 隔离文件目录，文档工具和 execute 工具只访问当前用户 workspace。
- 附件与多模态解析：TUI/Gateway 支持附件上传，Agent graph 支持附件解析节点和可配置多模态模型。
- 记忆系统：支持 Redis 短期队列、MongoDB 长期记忆、近期画像、经验教训、预测记忆、Milvus 向量检索和 durable post-turn jobs。
- 主动 HEARTBEAT：Agent 维护 `/memories/heartbeat.json`，Gateway 对在线 session 周期 prepare，并在需要时触发普通 Agent stream。
- 定时任务：Agent 通过 Gateway 创建提醒、一次性任务和周期任务；Scheduler Worker 负责扫描、续租、执行和完成通知。
- 会话编排：可选 Kafka conversation worker 串行消费渠道消息、处理 interrupt/cancel，并异步回推 channel egress。
- Session mailbox：可选 Redis 在线 session 邮箱，支持 Gateway 间或外部服务向在线 session 投递消息。
- Channel 客户端：`orange-channel` 统一管理 TUI 与内置浏览器 Web UI，二者配置分离且默认启用。
- LangChain Web channel：默认启用 `/v1/channels/langchain-web/*` SSE 渠道，供内置 Web UI 或兼容客户端接入 Gateway。
- Gateway 评测：支持上传 JSONL 数据集、异步运行 eval、确定性规则校验、可选 judge、结果分页和敏感信息脱敏。
- 可观测性：Agent/Gateway 记录运行、事件、heartbeat、scheduler、eval 和审计数据，便于排错和回放。

## 快速开始

### 1. 安装

需要 Python 3.11 或更新版本。

```sh
python -m pip install -e ".[dev]"
```

### 2. 准备配置

运行时默认优先读取本地配置：

- `config/orange-agent.yaml`
- `config/orange-gateway.yaml`
- `config/orange-gateway-sw.yaml`
- `config/orange-channel-tui.yaml`
- `config/orange-channel-web.yaml`

如果本地文件不存在，会回退到：

- `config/templates/orange-agent.yaml`
- `config/templates/orange-gateway.yaml`
- `config/templates/orange-gateway-sw.yaml`
- `config/templates/orange-channel-tui.yaml`
- `config/templates/orange-channel-web.yaml`

首次部署建议复制模板后修改 API key、数据库和模型地址：

```sh
cp config/templates/orange-agent.yaml config/orange-agent.yaml
cp config/templates/orange-gateway.yaml config/orange-gateway.yaml
cp config/templates/orange-gateway-sw.yaml config/orange-gateway-sw.yaml
cp config/templates/orange-channel-tui.yaml config/orange-channel-tui.yaml
cp config/templates/orange-channel-web.yaml config/orange-channel-web.yaml
```

最小本地验证通常至少要配置：

- `config/orange-agent.yaml` 中 `api_keys.bailian.api_key`
- MongoDB、Redis、Milvus、ZooKeeper 地址，或关闭依赖这些服务的能力
- `agent.scheduled_tasks.gateway_url` 指向 Gateway
- `gateway.agent_url` 指向 Agent

### 3. 检查配置和运行时

只校验 Agent 配置：

```sh
orange-agent --config config/orange-agent.yaml --check
```

构建 Agent runtime 但不启动 HTTP 服务：

```sh
orange-agent --config config/orange-agent.yaml --run
```

### 4. 启动服务

启动 Agent，默认监听 `127.0.0.1:8081`：

```sh
orange-agent --config config/orange-agent.yaml --host 127.0.0.1 --port 8081
```

启动 Gateway，默认监听 `127.0.0.1:8080`：

```sh
orange-gateway serve --host 127.0.0.1 --port 8080 --agent-url http://127.0.0.1:8081
```

兼容简写也可直接运行：

```sh
orange-gateway --host 127.0.0.1 --port 8080 --agent-url http://127.0.0.1:8081
```

启动 TUI：

```sh
orange-channel tui start --gateway-url http://127.0.0.1:8080
```

启动浏览器 Web UI，默认监听 `127.0.0.1:3000`：

```sh
orange-channel web-ui start --gateway-url http://127.0.0.1:8080
```

停止由 channel CLI 启动的后台 Web UI：

```sh
orange-channel web-ui stop
```

### 5. 启动后台 Worker

定时任务 worker：

```sh
orange-gateway-sw --worker-id worker-1
```

等价命令：

```sh
orange-gateway scheduler-worker --worker-id worker-1
gateway-scheduler-worker --worker-id worker-1
```

Kafka 会话编排 worker：

```sh
gateway-conversation-worker --worker-id conversation-worker-1
```

Post-turn 记忆后处理 worker：

```sh
orange-agent-post-turn-worker
```

定时任务、系统巡检、会话编排和 durable post-turn jobs 都依赖对应 worker 常驻运行；API 进程只负责接收请求和创建记录。

## 配置文件使用指南

### Agent 配置

`config/orange-agent.yaml` 控制 Agent 服务、模型、工具、记忆、沙箱和 graph 节点。主要字段如下：

- `logging.log_dir`：日志根目录。相对路径按项目根目录解析。
- `api_keys`：OpenAI 兼容模型 provider。默认 CLI 使用 `bailian`，可通过 `orange-agent --provider <name>` 切换。
- `agent`：Agent 运行时配置，`user_id` 必须由调用方显式传入，空值或空白会被拒绝。
- `agent.expose_thinking`：是否输出 sanitized trace。不会暴露模型原始思考。
- `agent.documents`：注册 `read_document`、`write_document`、`edit_document`，并限制读取字符数、表格行数和 PDF 页数。
- `agent.scheduled_tasks`：注册 `create_scheduled_task`，通过 Gateway API 写入 scheduled task。
- `agent.heartbeat`：注册 heartbeat 记忆工具，并提供 Gateway prepare 所需整理/筛选能力。
- `agent.cancel_bus`：Redis Pub/Sub 跨进程取消总线；多 Agent 节点部署时建议启用。
- `agent.skills`：DeepAgents skill source 目录。
- `agent.subagents`：DeepAgents SubAgent 配置。`general_purpose_enabled` 控制内置 `general-purpose`；`enabled` 控制自定义 `definitions` 是否传入 `create_deep_agent`。
- `agent.web`：`provider: bailian` 使用百炼内置 `web_search/web_extractor`；`provider: tavily` 使用 Tavily，可选 Exa。
- `agent.memory`：长期记忆总开关及 MongoDB、短期 Redis、压缩记忆、近期画像、经验教训、prediction、post-turn jobs、memory_search 和 onboarding normalization。
- `agent.checkpoint`：Redis LangGraph checkpoint，支持 TTL 和每 thread checkpoint 裁剪。
- `agent.runtime`：首 token 超时、总响应超时、递归步数、DeepAgents debug、Web 工具 loop guard。
- `agent.observability`：Agent run/event/artifact 观察记录。
- `agent.sandbox`：DeepAgents execute 后端，支持 Python、TypeScript/Deno、shell、网络和输出限制。
- `agent.shell_audit`：shell 命令审计模型配置。
- `agent.interpreter`：QuickJS code interpreter middleware 配置。
- `agent.embedding` 与 `agent.milvus`：向量化和 Milvus collection 配置。
- `nodes`：外层 LangGraph 节点配置，包括合规审核、附件解析、短期/长期记忆加载、query rewrite、意图拆分、意图召回、上下文组装和 DeepAgents 节点超时。

新增或修改配置字段时，必须同步更新模板 YAML 附近注释，说明用途、取值约束，以及空值或 `null` 的效果。

### Gateway 配置

`config/orange-gateway.yaml` 控制 Gateway 服务、会话编排、评测，以及与主进程相关的 Mongo 与通知配置。主要字段如下：

- `logging.log_dir`：日志根目录。
- `gateway.agent_url`：Agent 服务 base URL。CLI `--agent-url` 和环境变量 `ORANGE_AGENT_URL` 可覆盖。
- `gateway.agent_wait_heartbeat_seconds`：等待 Agent SSE 时发送 trace heartbeat 的间隔。
- `gateway.heartbeat`：Gateway 进程内在线 session HEARTBEAT 扫描。
- `gateway.session_mailbox`：Redis 在线 session mailbox HTTP API 和 owner 刷新配置。
- `gateway.langchain_web`：LangChain Web UI channel endpoint 配置，默认开放 `/v1/channels/langchain-web/*`。
- `gateway.mongodb`：用户、会话、审计、定时任务、heartbeat、系统任务、channel、conversation、interrupt、eval 的 collection 名称。
- `gateway.evals`：JSONL 评测运行并发、最大并发和结果预览长度。
- `gateway.conversation`：Kafka 会话编排 topic、consumer group、lease、actor 数量和队列容量。
- `gateway.scheduler`：Gateway 侧的定时任务存储与完成通知配置；worker 的 poll、lease、ZooKeeper、heartbeat 和系统巡检参数在 `config/orange-gateway-sw.yaml`。

### Channel 配置

`config/orange-channel-tui.yaml` 控制 `orange-channel tui`，`config/orange-channel-web.yaml` 控制 `orange-channel web-ui`：

- `channel.tui.enabled`：是否允许默认启动 TUI，默认 `true`。
- `channel.tui.gateway_url`：TUI 连接的 Gateway HTTP 地址，启动时会转换为 WebSocket。
- `channel.tui.default_user_id`：TUI 默认用户；`null` 表示使用本机持久化 device user id。
- `channel.web_ui.enabled`：是否允许默认启动内置浏览器 Web UI，默认 `true`。
- `channel.web_ui.host` 与 `channel.web_ui.port`：Web UI 本地监听地址和端口。
- `channel.web_ui.gateway_url`：浏览器调用的 Gateway HTTP 地址，会访问 `/v1/channels/langchain-web/*`。
- `channel.web_ui.default_tenant_id`、`default_user_id`、`default_session_id`：Web UI 表单默认身份值。

### 依赖建议

生产或类生产环境建议把 Agent、Gateway 和 Worker 分进程部署，并为外部依赖提供健康检查：

- MongoDB：Gateway 会话/审计/eval/任务数据，Agent 记忆和 post-turn jobs。
- Redis：checkpoint、短期记忆、取消总线、session mailbox 和 scheduler 通知。
- Milvus：压缩记忆、经验教训和 prediction 向量检索。
- ZooKeeper：Scheduler Worker 分片协调。
- Kafka：可选 conversation worker 的 ingress/egress/event topic。
- OpenAI 兼容模型服务：聊天、多模态、审核、记忆整理、query rewrite、embedding 等。

## 架构

### 进程视图

```mermaid
flowchart LR
    TUI[orange-channel tui start] -->|WebSocket /v1/ws| Gateway[orange-gateway]
    WebUI[LangChain Web UI] -->|SSE channel| Gateway
    Channel[Webhook/Channel Adapter] -->|Kafka ingress| ConvWorker[gateway-conversation-worker]
    ConvWorker -->|Agent stream command| Gateway
    Gateway -->|SSE /v1/chat/stream| Agent[orange-agent]
    Agent --> Model[OpenAI-compatible models]
    Agent --> Redis[(Redis)]
    Agent --> Mongo[(MongoDB)]
    Agent --> Milvus[(Milvus)]
    Agent --> Workspace[(User workspace)]
    Scheduler[orange-gateway-sw] --> Mongo
    Scheduler --> ZooKeeper[(ZooKeeper)]
    Scheduler --> Gateway
    PostTurn[orange-agent-post-turn-worker] --> Mongo
    PostTurn --> Milvus
```

### 请求数据流

1. TUI 或渠道适配器提交消息到 Gateway。
2. Gateway 校验用户、会话、附件和消息格式，写入审计记录。
3. Gateway 调用 Agent SSE，转发 delta、trace、ask、done、error、canceled。
4. Agent 外层 graph 依次执行合规审核、附件解析、记忆加载/召回、上下文组装和 DeepAgents。
5. DeepAgents 根据配置使用工具、skills、SubAgent、checkpoint、memory store 和 workspace。
6. 成功回合写入短期记忆，并创建 post-turn jobs 进行压缩记忆、长期记忆、近期画像、经验教训和 prediction 后处理。
7. Gateway 更新会话/审计状态，并按需要把结果推送给 TUI、channel egress 或 mailbox。

### Agent Graph

```mermaid
flowchart TD
    Start([START]) --> Compliance[compliance_review]
    Compliance -->|allowed| Attachment[attachment_parse]
    Compliance -->|blocked| Blocked[blocked_response]
    Attachment --> ShortTerm[short_term_memory_load]
    ShortTerm --> LongTerm[long_term_memory_load]
    LongTerm --> RouteGate[memory_route_gate]
    RouteGate --> Rewrite[query_rewrite]
    Rewrite --> IntentSplit[intent_split]
    IntentSplit --> IntentRecall[intent_memory_recall]
    IntentRecall --> Compose[message_context_compose]
    Compose --> DeepAgents[deepagents]
    DeepAgents --> End([END])
    Blocked --> End
```

节点禁用时通常返回空结果或回退结果，但 graph 链路保持稳定。DeepAgents 内部再根据配置暴露 `task`、`start_async_task`、工具、skills、filesystem 和 summarization middleware。

## Gateway 评测

评测数据集是 JSONL，每行一个单轮 case：

```json
{"case_id":"docs-basic","user_id":"eval-user","message":"用一句话说明 Orange Claw 2 的 Agent 和 Gateway 分别负责什么","expected":{"contains_all":["Agent","Gateway"]},"metadata":{"category":"docs"}}
```

字段说明：

- `case_id`：数据集内唯一。
- `user_id`：默认 `eval-user`。
- `session_id`：可省略；Gateway 会按 dataset/case 自动生成。
- `message`：发送给 Agent 的单轮输入。
- `timezone`：默认 `UTC`。
- `expected`：确定性规则，支持 `contains_any`、`contains_all`、`not_contains_any`、`regex_any`。
- `rubric`：可选自然语言评分标准；只有配置了 `eval_judge` 时才会执行 judge。
- `metadata`：任意元数据，持久化前会脱敏。

仓库提供 smoke 数据集：

```sh
evals/smoke.jsonl
```

上传并运行：

```sh
curl -X POST http://127.0.0.1:8080/v1/evals/datasets \
  --data-binary @evals/smoke.jsonl

curl -X POST http://127.0.0.1:8080/v1/evals/runs \
  -H "content-type: application/json" \
  -d '{"dataset_id":"dataset-...","concurrency":1,"tags":["smoke"]}'

curl http://127.0.0.1:8080/v1/evals/runs/eval-run-...
curl http://127.0.0.1:8080/v1/evals/runs/eval-run-.../results
```

当前 eval v1 只支持单轮文本 case，不支持 `turns` 和 `attachments` 字段。

## 最近实现的新功能

- 默认启用 DeepAgents 内置 `general-purpose` SubAgent。
- 默认启用自定义 SubAgent registry，并在模板中注册 `document-reviewer` 示例。
- Agent HEARTBEAT 记忆工具、Gateway 在线 heartbeat 扫描和 heartbeat run 查询 API。
- Redis cancel bus，用于多 Agent 进程取消同一运行。
- Durable post-turn jobs 和独立 `orange-agent-post-turn-worker`。
- Gateway eval 数据集上传、异步 eval run、规则校验、judge 接口和结果脱敏。
- Gateway session mailbox，支持 Redis FIFO 投递、owner TTL、并发 receive 限制和错误通知。
- Kafka conversation worker，支持同一 conversation 串行执行、cancel、恢复和 channel egress outbox。
- LangChain Web channel SSE 接入。
- 附件解析链路和 TUI 混合输入路径识别。
- Shell execute process runner、安全 allowlist 和 shell audit 配置。

## 模块结构

- `orange-agent/`：Agent 服务、DeepAgents runtime、graph 节点、工具、记忆、workspace、沙箱、附件、heartbeat 和 post-turn worker。
- `orange-gateway/`：FastAPI Gateway、WebSocket/SSE、会话审计、附件、定时任务、heartbeat、mailbox、conversation、eval 和 worker CLI。
- `orange-channel/`：统一 Channel 包，包含 Textual TUI、内置浏览器 Web UI、用户身份、附件输入和 onboarding 交互。
- `orange-common/`：日志、运行时健康、后台任务和共享 onboarding 字段。
- `config/templates/`：发布模板配置。
- `evals/`：评测 JSONL 数据集。
- `tests/`：pytest 自动化测试。

目录名使用连字符，Python import 包名使用下划线，例如 `orange-agent/` 对应 `orange_agent`。

## 开发与验证

运行全量测试：

```sh
python -m pytest
```

运行 lint：

```sh
python -m ruff check .
```

常用局部验证：

```sh
python -m pytest tests/test_agent_config.py tests/test_agent_build.py tests/test_gateway_evals.py -q
python -m ruff check tests/test_agent_config.py tests/test_agent_build.py tests/test_gateway_evals.py
```

已安装后的入口点：

```sh
orange-agent --help
orange-agent-post-turn-worker --help
orange-gateway --help
orange-gateway-sw --help
gateway-conversation-worker --help
orange-channel --help
```

## 作者

- 作者：licheng
- 邮箱：1031751607@qq.com

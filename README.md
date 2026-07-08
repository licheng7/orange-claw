# Orange Claw 2

Orange Claw 2 是一个面向多用户、多会话和分布式部署的智能助理系统。它把会话入口、Agent 推理、记忆后处理、定时任务、在线 session 通信和本地沙箱执行拆成清晰的运行边界：Gateway 负责入口、审计、附件、会话状态和对外 API；Agent 负责 LangGraph/DeepAgents、工具、SubAgent、记忆和用户 workspace；Channel 负责 TUI 与浏览器 Web UI；Worker 负责调度、恢复、异步任务和跨进程投递。

本仓库是 Python monorepo，根目录 `pyproject.toml` 统一安装 `orange_agent`、`orange_gateway`、`orange_channel` 和 `orange_common`。

## 架构概览

### 组件边界

- `orange-agent`：Agent 服务。封装外层 LangGraph、DeepAgents runtime、同步/异步 SubAgent、工具注册、记忆读写、Redis checkpoint、附件解析、本地沙箱和用户 workspace。
- `orange-gateway`：FastAPI Gateway。提供 WebSocket/SSE/HTTP API、会话审计、附件落盘、Agent stream 转发、eval、heartbeat、session mailbox、定时任务 API 和 conversation 编排。
- `orange-channel`：统一 Channel 客户端。包含 Textual TUI 与内置浏览器 Web UI，统一接入 Gateway。
- `orange-gateway-sw`：分布式 Scheduler Worker。基于 MongoDB 任务表、ZooKeeper 分片和 Redis 通知执行定时任务、heartbeat、系统任务。
- Conversation Worker/Actor：Gateway 会话编排组件。按 conversation key 串行执行，同一会话内保证顺序，不同会话可并发；支持 cancel、interrupt、恢复和 egress outbox。
- Post-turn Worker：对话完成后的记忆后处理链路。负责压缩记忆、长期记忆、近期画像、经验教训、预测记忆等 durable job。

```mermaid
flowchart LR
    TUI[orange-channel TUI] -->|WebSocket| Gateway[orange-gateway API]
    WebUI[Browser Web UI] -->|WebSocket /v1/ws| Gateway
    External[外部服务/Channel Adapter] -->|HTTP/Kafka/Redis ingress| Gateway

    Gateway -->|SSE /v1/chat/stream| Agent[orange-agent]
    Gateway -->|session mailbox API| Mailbox[(Redis/Mongo mailbox)]
    Gateway -->|conversation state/audit/eval| Mongo[(MongoDB)]
    Gateway -->|conversation queue / cancel / checkpoint| Redis[(Redis)]

    Agent --> Models[OpenAI-compatible Models]
    Agent --> AgentRedis[(Redis checkpoint/short-term/cancel)]
    Agent --> AgentMongo[(Mongo memory/post-turn jobs)]
    Agent --> Milvus[(Milvus vectors)]
    Agent --> Workspace[(workspace_dir/user_id)]

    Scheduler[orange-gateway-sw] --> Mongo
    Scheduler --> ZooKeeper[(ZooKeeper shards)]
    Scheduler --> Gateway
```

### 端到端请求流程

1. Channel 或外部服务把用户消息提交给 Gateway。
2. Gateway 校验用户、会话、附件和消息格式，写审计记录，并解析当前请求的 `workspace_mode`。
3. 如果启用 conversation 编排，消息进入按 conversation key 串行的 actor；同一会话排队，不同会话并行。
4. Gateway 调用 Agent SSE，并把 `delta`、`trace`、`reasoning`、`ask`、`done`、`error`、`canceled` 转发给客户端或 channel egress。
5. Agent 外层 LangGraph 做合规审核、常驻记忆加载、记忆路由、附件解析、短期/长期记忆召回、上下文组装，再进入 DeepAgents。
6. DeepAgents 根据路由和 workspace 模式使用工具、SubAgent、skills、checkpoint、memory store 和沙箱。
7. 完成后写短期记忆，并触发 post-turn durable jobs 更新长期记忆、近期画像、经验教训、预测记忆。
8. Gateway 更新审计、conversation 状态和 outbox；在线 session 可通过 mailbox 收到跨 session 或外部投递消息。

### LangGraph 主链路

当前 Agent 外层图把“是否需要上下文”和“是否允许工具”变成硬边界，而不是只依赖提示词。

```mermaid
flowchart TD
    Start([START]) --> Compliance[compliance_review]
    Compliance -->|blocked| Blocked[blocked_response]
    Compliance -->|allowed| Resident[user_resident_memory]
    Resident --> RouteGate[memory_route_gate]
    RouteGate -->|clarify| Clarify[clarification_interrupt]
    RouteGate -->|fast_path| FastOptional[attachment_parse? + short_term_memory_load]
    RouteGate -->|rewrite_only| RewritePath[attachment_parse? + short_term_memory_load + query_understanding/query_rewrite]
    RouteGate -->|full_recall| FullPath[attachment_parse? + short_term_memory_load + long_term_memory_load + query_understanding/query_analysis + intent_memory_recall]
    FastOptional --> Compose[message_context_compose]
    RewritePath --> Compose
    FullPath --> Compose
    Compose --> DeepAgents[deepagents]
    DeepAgents --> Review{response_relevance_review?}
    Review -->|disabled/pass| End([END])
    Review -->|revise| DeepAgents
    Blocked --> End
    Clarify --> End
```

路由含义：

- `fast_path`：简单闲聊、确认、感谢等路径。上下文组装只允许当前用户输入和附件解析结果，不注入短期历史、长期画像、召回或 extra context；工具策略会移除本轮工具，直接回答。
- `rewrite_only`：需要轻量消歧但不需要重召回。保留短期摘要、query rewrite 和附件结果，不注入长期记忆和经验召回。
- `full_recall`：需要完整背景时执行长期记忆加载、query analysis、意图召回和重排。
- `clarify`：需要向用户确认时走 interrupt，不进入 DeepAgents 常规回答。

## 分布式部署

Orange Claw 2 的进程天然可横向拆分。推荐生产形态是多 Agent、多 Gateway、多 Worker 加共享外部存储。

### 推荐进程拓扑

- Agent N 个副本：无本地状态依赖，运行时状态放在 Redis checkpoint、Mongo memory 和共享 workspace 中；Redis cancel bus 支持跨 Agent 节点取消。
- Gateway N 个副本：对外暴露 HTTP/WebSocket/SSE；会话、审计、eval、mailbox 和任务状态放入 MongoDB/Redis。
- Scheduler Worker N 个副本：通过 ZooKeeper 做 shard ownership，避免同一个定时任务被多 worker 执行。
- Conversation Worker/Actor：按 conversation key 串行化会话执行，适合接 Kafka/Redis ingress；lease 过期后可恢复，terminal active 和 active/pending 重复会被清理。
- Post-turn Worker：从 durable job 记录中处理记忆后置任务，可独立扩容。

### 外部依赖职责

- MongoDB：会话审计、conversation state、interrupt、eval、scheduler、heartbeat、长期记忆、近期画像、post-turn jobs。
- Redis：Agent checkpoint、短期记忆队列、取消总线、session mailbox owner/队列、conversation Redis session queue、scheduler 通知。
- Milvus：压缩记忆、经验教训、预测记忆和语义检索。
- ZooKeeper：Scheduler Worker 分布式分片和租约协调。
- Kafka：可选 channel ingress/egress/event topic，适合外部渠道接入和异步出站。
- 共享文件系统或对象存储挂载：Gateway 写入附件，Agent 在同一 `workspace_dir` 下读取附件和用户 workspace 文件。

### 幂等与恢复

- Gateway ingress 使用 upstream idempotency key 防重复入库。
- Redis conversation queue 使用 payload/session lease，避免同一 Redis payload 反复回放。
- Conversation snapshot 记录 active、pending、lease、interrupt 和 resume token，worker 重启后可恢复。
- Agent 附件解析基于内容哈希和解析配置缓存，成功和 unsupported 失败都会缓存，避免同一附件反复调用解析链或多模态模型。
- Agent checkpoint 使用 Redis TTL 和 thread checkpoint 裁剪，降低长期运行的存储膨胀。

## 强记忆系统

记忆不是单一上下文拼接，而是分层、异步、可召回、可降级的体系。

### 记忆层次

- 常驻系统约束：`config/ORANGE-AGENT.md` 每轮固定加载，作为最高优先级 system 约束。
- 常驻长期文档：Mongo 中的 `user_identity`、`user_preferences`、`recent_interests`、`explicit_memories`、`long_term_rules` 每轮确定性加载。
- 短期记忆：Redis pending/recent turn queue，保存近期对话摘要；Redis 不可用时可降级读取 Mongo 最近短期 turn。
- 压缩记忆：对长对话做主题/内容压缩，降低上下文成本。
- 长期记忆：MongoDB 保存结构化事实、偏好和规则，Milvus 支持语义检索。
- 经验教训：从工具、SubAgent、执行失败和流程调整中抽取 lessons，后续相似场景召回。
- 预测记忆：基于事实生成未来倾向或待观察项，可按配置写入和检索。
- Post-turn jobs：把在线回答和慢速记忆更新解耦，回答完成后再 durable 地做压缩、画像、经验和预测。

### 路由化上下文注入

`memory_route_gate` 决定本轮是否真的需要记忆。`message_context_compose` 按 route 做硬过滤：

- 简单闲聊不被历史带偏。
- 引用上一轮的问题保留短期摘要。
- 复杂任务才进入长期记忆和经验召回。
- 当前附件解析失败的旧记忆会被抑制，避免污染新附件请求。

同时 `RouteToolPolicyMiddleware` 把 route 元信息带到 DeepAgents 模型调用层：普通 `fast_path/rewrite_only/clarify` 且非 workspace 写入任务会直接移除工具，减少无意义多轮工具调用。

## 多 Session 通信机制

Orange Claw 2 支持在线 session 之间和外部服务到 session 的投递。

- Gateway session mailbox 提供 send/receive/ack API。
- 在线 WebSocket session 会注册 owner，并周期刷新 TTL。
- 消息可以按 tenant、user、session 或可解析目标投递。
- Redis/Mongo mailbox store 支持 FIFO、最大消息大小、receive 并发限制、ack 和错误通知。
- Agent 侧提供 `send_session_mailbox_message` 工具，允许一个会话把结果、提醒或协作消息投递给另一个在线 session。
- 该机制不要求两个 session 在同一 Gateway 进程上，适合多 Gateway 副本部署。

典型场景：

- 一个长任务 session 完成后通知另一个在线终端。
- Scheduler/Heartbeat 通过 Gateway 给在线用户推送提醒。
- 外部系统通过 Gateway mailbox API 向指定 session 注入业务事件。

## SubAgent 与任务委派

Agent 同时支持同步 SubAgent 和异步（回调）SubAgent。

- 同步 SubAgent：通过 DeepAgents 原生 `task` 工具委派。适合文档审查、代码阅读、信息整理等需要主 Agent 等待结果的任务。
- 内置 `general-purpose`：可按配置开启，提供通用委派路径。
- 自定义 SubAgent registry：`agent.subagents.definitions` 可配置名称、描述、system prompt、模型、工具子集、skills 和 response format。
- 异步 SubAgent：`agent.async_subagents.definitions` 可配置远端 `graph_id`、`url`、headers 和 callback topic。适合耗时任务、远端专用 agent 或需要回调通知的任务。
- 工具隔离：SubAgent 可继承主 Agent 工具，也可以显式限制工具 allowlist；skills 可继承、选择或禁用。

## 沙箱与本地执行防护

Orange Claw 2 的本地执行能力围绕“可适配后端 + 多层防护”设计。

- Workspace 隔离：所有文档工具和 execute 工具都限制在 `workspace_dir/<user_id>/`。
- Workspace intent：普通聊天是 `none`，附件任务是 `attachment`，交付物是 `deliverable`，代码任务是 `coding`，记忆确认是 `memory_only`。只有允许写入的模式能持久化 workspace 文件。
- 工具可见性收敛：route tool policy 在简单路径移除工具，避免闲聊误触发执行或搜索。
- Memory-only guard：记忆确认类请求禁止把 `/memories/...` 写成伪本地文件。
- Shell allowlist：低风险命令可按前缀放行，但仍受 workspace 路径限制，不支持管道、重定向和命令替换绕过。
- 安全脚本快速通道：严格匹配 `python/python3 <workspace .py>` 和 `deno run <workspace .ts>` 的单脚本命令可跳过额外审核。
- Shell audit：高风险 shell 命令可接入模型审计和人工确认。
- Runner 限制：支持 Python、TypeScript/Deno、shell 开关、网络开关、超时、最大输出字节和 shell isolation。
- 生产建议：本地 process runner 应运行在 Docker/K8s/VM 等外层隔离中，Orange 的路径、工具和审计防护作为应用层防线。

## 核心功能

- 多轮流式对话：SSE/WebSocket 输出、取消、公开 trace、checkpoint 和 graph 节点生命周期日志。
- 路由化 Agent Graph：合规、常驻记忆、记忆路由、附件解析、短期/长期记忆、query understanding、意图召回、上下文组装和 DeepAgents。
- 强记忆系统：Redis 短期队列、MongoDB 长期记忆、Milvus 语义检索、近期画像、经验教训、预测记忆和 durable post-turn jobs。
- 附件与多模态解析：Gateway/TUI 支持附件上传，Agent 支持文本、Markdown、HTML、PDF、DOCX、XLSX、图片和多模态模型解析；解析结果有内容哈希缓存。
- 同步/异步 SubAgent：支持 DeepAgents 原生 task、自定义 SubAgent registry 和远程 AsyncSubAgent。
- Session mailbox：支持跨 session、跨 Gateway 副本和外部服务投递在线消息。
- 定时任务与 HEARTBEAT：Agent 创建提醒/周期任务，Gateway Scheduler Worker 分布式执行；在线 session heartbeat 可主动触发普通 Agent stream。
- Conversation 编排：同一 conversation 串行、不同 conversation 并行，支持 cancel、interrupt、恢复、outbox 和回放防护。
- Channel 客户端：TUI 与浏览器 Web UI，统一接入 Gateway。
- Gateway 评测：JSONL 数据集、异步 eval run、规则校验、可选 judge、结果分页和脱敏。
- 可观测性：Agent/Gateway 记录运行、事件、heartbeat、scheduler、eval、审计和上下文诊断。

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

如果本地文件不存在，会回退到 `config/templates/` 下的同名模板。

首次部署建议复制模板后修改 API key、数据库、Redis、Milvus、ZooKeeper、模型地址和共享 workspace：

```sh
cp config/templates/orange-agent.yaml config/orange-agent.yaml
cp config/templates/orange-gateway.yaml config/orange-gateway.yaml
cp config/templates/orange-gateway-sw.yaml config/orange-gateway-sw.yaml
cp config/templates/orange-channel-tui.yaml config/orange-channel-tui.yaml
cp config/templates/orange-channel-web.yaml config/orange-channel-web.yaml
```

最小本地验证通常至少要配置：

- `config/orange-agent.yaml` 中的 provider API key、`base_url` 和 `model`
- `gateway.agent_url` 指向 Agent
- `agent.scheduled_tasks.gateway_url` 指向 Gateway
- Gateway 附件目录和 Agent `agent.sandbox.workspace_dir` 指向同一个共享目录
- MongoDB、Redis、Milvus、ZooKeeper 地址，或关闭依赖这些服务的能力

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

启动浏览器 Web UI 前先构建 React/Vite 前端；Python 服务只托管构建后的静态文件。默认监听
`127.0.0.1:3000`：

```sh
cd orange-channel/web-ui
npm install
npm run build
cd ../..
```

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

定时任务、系统巡检、会话编排和 post-turn 记忆后处理都依赖对应后台 worker 常驻运行；API 进程只负责接收请求和创建记录。

## 配置文件使用指南

### Agent 配置

`config/orange-agent.yaml` 控制 Agent 服务、模型、工具、记忆、沙箱和 graph 节点。主要字段如下：

- `logging.log_dir`：日志根目录。相对路径按项目根目录解析。
- `api_keys`：OpenAI 兼容模型 provider。默认 CLI 使用 `bailian`，可通过 `orange-agent --provider <name>` 切换。
- `agent`：Agent 运行时配置，`user_id` 必须由调用方显式传入，空值或空白会被拒绝。
- `agent.documents`：注册 `read_document`、`write_document`、`edit_document`，并限制读取字符数、表格行数和 PDF 页数。
- `agent.scheduled_tasks`：注册 `create_scheduled_task`，通过 Gateway API 写入 scheduled task。
- `agent.heartbeat`：注册 heartbeat 记忆工具，并提供 Gateway prepare 所需整理/筛选能力。
- `agent.cancel_bus`：Redis Pub/Sub 跨进程取消总线；多 Agent 节点部署时建议启用。
- `agent.skills`：DeepAgents skill source 目录。
- `agent.subagents`：同步 SubAgent 配置。`general_purpose_enabled` 控制内置通用委派；`definitions` 控制自定义 SubAgent。
- `agent.async_subagents`：远程 AsyncSubAgent 配置，支持 URL、headers 和 callback topic。
- `agent.web`：`provider: bailian` 使用百炼内置 `web_search/web_extractor`；`provider: tavily` 使用 Tavily，可选 Exa。
- `agent.memory`：长期记忆总开关及 MongoDB、短期 Redis、压缩记忆、近期画像、经验教训、prediction、post-turn jobs、memory_search 和 onboarding normalization。
- `agent.checkpoint`：Redis LangGraph checkpoint，支持 TTL 和每 thread checkpoint 裁剪。
- `agent.runtime`：首 token 超时、总响应超时、递归步数、DeepAgents debug、Web 工具 loop guard。
- `agent.observability`：Agent run/event/artifact 观察记录。
- `agent.sandbox`：DeepAgents execute 后端，支持 Python、TypeScript/Deno、shell、网络、超时和输出限制。
- `agent.shell_audit`：shell 命令审计模型配置。
- `agent.interpreter`：QuickJS code interpreter middleware 配置。
- `agent.embedding` 与 `agent.milvus`：向量化和 Milvus collection 配置。
- `nodes`：外层 LangGraph 节点配置，包括合规审核、常驻记忆、附件解析、记忆路由、短期/长期记忆加载、query rewrite/query analysis、意图召回、上下文组装、DeepAgents 和响应相关度评审。

新增或修改配置字段时，必须同步更新模板 YAML 附近注释，说明用途、取值约束，以及空值或 `null` 的效果。

### Gateway 配置

`config/orange-gateway.yaml` 控制 Gateway 服务、会话编排、评测，以及与主进程相关的 Mongo 与通知配置。主要字段如下：

- `logging.log_dir`：日志根目录。
- `gateway.agent_url`：Agent 服务 base URL。CLI `--agent-url` 和环境变量 `ORANGE_AGENT_URL` 可覆盖。
- `gateway.attachment_workspace_dir`：Gateway 附件落盘目录，必须与 Agent workspace 共享。
- `gateway.agent_wait_heartbeat_seconds`：等待 Agent SSE 时发送 trace heartbeat 的间隔。
- `gateway.heartbeat`：Gateway 进程内在线 session HEARTBEAT 扫描。
- `gateway.session_mailbox`：Redis/Mongo 在线 session mailbox API、owner 刷新、receive 限制和消息大小配置。
- `gateway.langchain_web`：LangChain Web UI channel endpoint 配置，默认开放 `/v1/channels/langchain-web/*`。
- `gateway.mongodb`：用户、会话、审计、定时任务、heartbeat、系统任务、channel、conversation、interrupt、eval 的 collection 名称。
- `gateway.evals`：JSONL 评测运行并发、最大并发和结果预览长度。
- `gateway.conversation`：conversation queue、lease、actor 数量、队列容量、Kafka egress/outbox 等会话编排参数。
- `gateway.scheduler`：Gateway 侧的定时任务存储与完成通知配置；worker 的 poll、lease、ZooKeeper、heartbeat 和系统巡检参数在 `config/orange-gateway-sw.yaml`。

### Channel 配置

`config/orange-channel-tui.yaml` 控制 `orange-channel tui`，`config/orange-channel-web.yaml` 控制 `orange-channel web-ui`：

- `channel.tui.enabled`：是否允许默认启动 TUI，默认 `true`。
- `channel.tui.gateway_url`：TUI 连接的 Gateway HTTP 地址，启动时会转换为 WebSocket。
- `channel.tui.default_user_id`：TUI 默认用户；`null` 表示使用本机持久化 device user id。
- `channel.web_ui.enabled`：是否允许默认启动内置浏览器 Web UI，默认 `true`。
- `channel.web_ui.host` 与 `channel.web_ui.port`：Web UI 本地监听地址和端口。
- `channel.web_ui.gateway_url`：浏览器调用的 Gateway HTTP 地址，会派生 `/v1/ws` 和 `/v1/chat/cancel`。
- `channel.web_ui.default_tenant_id`：兼容旧配置保留；`/v1/ws` 主流程不使用 tenant 参与队列 key。
- `channel.web_ui.default_user_id`、`default_session_id`：Web UI 初始身份值；Gateway 回包后同步 session。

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

- LangGraph route-based 上下文隔离：`fast_path`、`rewrite_only`、`full_recall` 使用不同上下文注入边界，避免简单闲聊被历史带偏。
- RouteToolPolicyMiddleware：普通快速路径自动移除工具，降低无意义多轮工具调用。
- 附件解析幂等缓存：同一附件内容和解析配置复用成功或失败结果，降低附件消息回放成本。
- Gateway recovery 增强：terminal active 清理、active/pending 去重、conversation lease 恢复，减少重复回放。
- 远程 AsyncSubAgent 配置：支持远端 graph URL、headers 和 callback topic。
- Session mailbox：支持跨 session、跨 Gateway 副本和外部服务投递在线消息。
- Redis cancel bus：多 Agent 副本下可取消同一运行。
- Durable post-turn jobs：把长期记忆、近期画像、经验教训和预测记忆后处理从在线回答链路中解耦。
- React/Vite 内置浏览器 Web UI，复用 TUI 的 Gateway `/v1/ws` 协议。
- Shell execute 多层防护：workspace intent、allowlist、安全脚本快速通道、shell audit 和执行超时/输出限制。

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
orange-gateway --help
orange-gateway-sw --help
orange-channel --help
```

## 作者

- 作者：licheng
- 邮箱：1031751607@qq.com

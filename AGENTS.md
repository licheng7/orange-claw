# 仓库指南

## 项目结构与模块组织

本仓库是 Orange Claw 2 的 Python monorepo 骨架。它使用一个根目录 `pyproject.toml` 和三个模块目录：

- `orange-agent/src/orange_agent/` 用于面向 DeepAgents 的 agent 包。
- `orange-gateway/src/orange_gateway/` 用于 FastAPI gateway 包。
- `orange-channel/src/orange_channel/` 用于统一 Channel 包，其中 `orange_channel.tui` 是唯一 TUI 实现。

目录名使用连字符，Python import 包名使用下划线。新增模块应聚焦于单一职责。自动化测试放在 `tests/` 下；当按被覆盖的包或行为镜像目录结构能提升可读性时，应这样组织测试。避免过早引入宽泛的工具模块，直到重复使用让抽象变得值得。

## 构建、测试与开发命令

以 editable 模式安装项目和开发工具：

```sh
python -m pip install -e ".[dev]"
```

运行测试和 lint 检查：

```sh
python -m pytest
python -m ruff check .
```

安装后运行本地入口点：

```sh
orange-agent --help
orange-gateway --host 127.0.0.1 --port 8080
orange-channel tui start --gateway-url http://127.0.0.1:8080
```

## 编码风格与命名约定

使用标准 Python 命名：模块、函数和变量使用 `snake_case`；类使用 `PascalCase`；CLI 选项和 API 字段使用描述性名称。模块应保持在便于审查的大小。针对行为变更的提交中，避免无关的格式化扰动。

Ruff 是默认 linter。当 lint 或格式化规则发生变化时，同步更新 `pyproject.toml`。

## 配置与方法文档

`config/orange-agent.yaml` 和 `config/orange-gateway.yaml` 中每个配置项附近都必须有注释，说明其用途、受限时可接受的取值，以及空值或 `null` 在有意义时会产生的效果。新增配置字段时，必须在同一次变更中更新 YAML 注释。

新增或修改 Python 函数、类方法时，必须新增或更新方法级文档。优先使用简洁的 docstring，说明方法职责、重要副作用，以及任何不明显的校验或回退行为。

## 测试指南

使用 pytest 为新行为添加测试。测试文件命名为 `test_<feature>.py`，断言应聚焦于公开行为。

修复 bug 时，在可行情况下应包含回归覆盖。如果某项变更暂时无法自动化测试，应在 pull request 中记录手动验证步骤。

## Commit 与 Pull Request 指南

这里目前还没有 Git 历史，因此后续使用简单约定：commit message 使用祈使语气并带明确范围，例如 `Add parser tests` 或 `Document setup commands`。

Pull request 应说明目的、列出重要变更、包含测试结果或手动验证记录；涉及 UI 变更时，应提供截图。

## 编码要求
1、新增/修改代码时要增加/变更方法注释，添加注释很重要
2、强调类和方法的封装，每个方法只做一件事
3、自定义的工具放到独立文件夹下，且每个工具独立类文件

## change log
1、从下一次更新代码开始，当前工程目录下创建change-log文件夹，每次更新要新建一个log日志记录本次变更了什么，log格式为change-log-YYYY-MM-DD-HH-MM-SS，log记录使用中文

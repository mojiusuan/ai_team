# AI Team MCP Server

五款国产 AI 组成的协作团队，通过 MCP (Model Context Protocol) 协议集成到 Claude Code 中使用。

## 团队成员

| AI | 模型 | 角色 | 擅长 |
|----|------|------|------|
| **DeepSeek** | deepseek-chat | 总架构师 | 架构设计、需求拆解、技术决策、任务拆解 |
| **Qwen** | qwen3.5-plus / qwen-vl-max | 视觉与体验专家 | 看图理解、前端开发、UI/UX 设计、数据可视化 |
| **Kimi** | kimi-k2.6 | 代码工匠 | 代码实现、工程实践、性能优化、代码集成 |
| **StepFun** | step-2-16k | 魔鬼代言人 | 安全审查、逻辑缺陷发现、边界条件验证 |
| **GLM-5** | glm-5 (DashScope) | 跨界审视者 | 跨范式审视、盲区发现、多角度审查 |

## 工具列表

### 🔧 基础工具

| 工具 | 说明 |
|------|------|
| `ai_chat` | 与任意 AI 自由对话 |
| `health_check` | 检查所有 AI 的 API Key 配置和连通性 |

### 🎯 专业工具

| 工具 | 说明 |
|------|------|
| `qwen_vision` | Qwen 看图分析（支持 URL 图片） |
| `kimi_review` | Kimi 代码审查 |
| `deepseek_reason` | DeepSeek 深度推理 |
| `stepfun_verify` | StepFun 反向验证结论 |

### 🤝 协作工具

| 工具 | 说明 |
|------|------|
| `ai_pipeline` | 串联接力（A→B→C 依次处理） |
| `ai_panel` ⭐ | **圆桌讨论 + 执行阶段**（核心功能） |
| `ai_debate` | 一对一结构化辩论 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

复制 `.env.example` 为 `.env`，填入各平台的 API Key：

```bash
# DeepSeek (platform.deepseek.com)
DEEPSEEK_API_KEY=sk-xxx

# Qwen / GLM-5 (dashscope.aliyuncs.com)
QWEN_API_KEY=sk-xxx

# Kimi / Moonshot (platform.moonshot.cn)
MOONSHOT_API_KEY=sk-xxx

# StepFun (platform.stepfun.com)
STEPFUN_API_KEY=sk-xxx
```

### 3. 配置 Claude Code MCP

在 `~/.claude/.mcp.json` 中添加：

```json
{
  "mcpServers": {
    "ai-team": {
      "command": "python3",
      "args": ["C:/Users/23600/ai-team-server/ai-team-mcp.py"]
    }
  }
}
```

### 4. 开始使用

在 Claude Code 中直接调用：

```
# 圆桌讨论
ai_panel topic="微服务拆分方案" participants="deepseek,kimi,stepfun" rounds=2

# 讨论 + 自动编码（新功能！）
ai_panel topic="写一个 Flask TODO 应用，含前端页面和后端 API" rounds=1 execute=True

# 一对一辩论
ai_debate topic="用 Redis 还是 Kafka 做消息队列"

# 串联接力
ai_pipeline task="设计数据库 schema" steps="deepseek→kimi"

# 自由对话
ai_chat ai="kimi" message="帮我审查这段代码"
```

## ai_panel 执行阶段 (`execute=True`)

启用 `execute=True` 后，讨论结束后自动进入编码阶段：

```
讨论阶段
  ├── Round 1: 各 AI 独立方案
  ├── Round 2+: 互相回应
  └── 主持人总结

执行阶段（NEW!）
  ├── Step 1: DeepSeek 拆解任务 → JSON 子任务列表
  ├── Step 2: 并行编码（asyncio.gather）
  │   ├── 前端/UI → Qwen
  │   ├── 后端逻辑 → Kimi
  │   └── 架构/基础设施 → DeepSeek
  ├── Step 3: Kimi 集成 → 完整项目代码
  └── Step 4: 并行审查
      ├── StepFun → 安全/Bug 审查
      └── GLM-5 → 盲区/边界审查
```

## 项目结构

```
ai-team-server/
├── ai-team-mcp.py    # MCP Server 主程序（所有工具）
├── requirements.txt  # Python 依赖
└── .env              # API Key 配置（不提交到 Git）
```

## 依赖

- Python ≥ 3.10
- openai ≥ 1.0.0
- mcp ≥ 1.0.0（FastMCP）
- httpx ≥ 0.28.0
- python-dotenv ≥ 1.0.0

## License

MIT

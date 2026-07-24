#!/usr/bin/env python3
"""
AI Team MCP Server — 五个国产 AI 组成的协作团队

十一个 MCP Tools：
  qwen_vision    — Qwen 看图
  kimi_review    — Kimi 审查代码
  deepseek_reason— DeepSeek 深度推理
  stepfun_verify — StepFun 验证结论
  ai_chat        — 自由对话（跟任意一个 AI 聊天）
  ai_pipeline    — 串联接力（A→B→C，支持自动重试）
  ai_panel       — 圆桌讨论 ⭐（核心功能，支持 save_to + 结构化总结）
  ai_evaluate    — 多模型评估 🆕（多 AI 回答 + 多维打分排名）
  ai_debate      — 一对一辩论（结构化辩论 + 数字评分矩阵）
  health_check   — 健康检查（检测所有 AI 连通性）
  check_balance  — 余额查询 💰（查询 DeepSeek/Kimi/StepFun 剩余额度）

v2.1 升级：
  - call_ai 自动重试（指数退避）+ Token 用量追踪
  - ai_pipeline 支持 max_retries 参数
  - ai_debate 裁判输出结构化评分矩阵（4维 × 1-10分）
  - ai_panel 总结输出共识表格 + 分歧矩阵 + 风险排序
  - check_balance 一键查询多平台 API 余额
"""

import os
import json
import asyncio
import logging
import random
from typing import Optional

from openai import AsyncOpenAI
import httpx
from mcp.server.fastmcp import FastMCP

# 加载 .env 文件（优先级：~/ai-team-server/.env > 当前目录 .env）
try:
    from dotenv import load_dotenv

    _home_env = os.path.expanduser("~/ai-team-server/.env")
    if os.path.exists(_home_env):
        load_dotenv(_home_env)
    else:
        load_dotenv()
except ImportError:
    pass

# ============================================================
# 日志
# ============================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai-team-server")

# ============================================================
# 配置
# ============================================================
CONFIG = {
    "qwen": {
        "api_key": os.getenv("QWEN_API_KEY", ""),
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "vision_model": "qwen-vl-max",
        "text_model": "qwen3.5-plus",
        "label": "Qwen 视觉专家",
        "temperature": 0.7,
    },
    "kimi": {
        "api_key": os.getenv("MOONSHOT_API_KEY", ""),
        "base_url": "https://api.moonshot.cn/v1",
        "model": "kimi-k2.6",
        "label": "Kimi 代码工匠",
        "temperature": 1.0,  # kimi-k2.6 只允许 temperature=1
    },
    "deepseek": {
        "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "label": "DeepSeek 总架构师",
        "temperature": 0.7,
    },
    "stepfun": {
        "api_key": os.getenv("STEPFUN_API_KEY", ""),
        "base_url": "https://api.stepfun.com/v1",
        "model": "step-1o-turbo-vision",
        "label": "StepFun 魔鬼代言人",
        "temperature": 0.7,
    },
}

DEFAULT_ROLES = {
    "deepseek": "总架构师（负责整体架构设计、需求拆解、核心技术决策）",
    "qwen": "视觉与体验专家（负责看图理解、前端体验、UI/UX 设计）",
    "kimi": "代码工匠（负责代码实现、工程实践、性能优化）",
    "stepfun": "魔鬼代言人（专门找漏洞、逻辑缺陷、安全隐患，质疑一切假设）",
    "glm-5": "跨界审视者（从不同训练范式的视角发现问题，补充其他 AI 的盲区）",
}

# ============================================================
# MCP Server
# ============================================================
mcp = FastMCP("AI Team Server")


# ============================================================
# 辅助函数
# ============================================================

def get_client(ai_name: str) -> tuple[AsyncOpenAI, str, str]:
    """
    根据 AI 名称返回 (client, model, label)。
    glm-5 特殊处理：使用 Qwen 的 DashScope client，model 传 "glm-5"。
    """
    if ai_name == "glm-5":
        api_key = os.getenv("QWEN_API_KEY", "")
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        return client, "glm-5", "GLM-5 跨界审视者"

    cfg = CONFIG.get(ai_name)
    if not cfg:
        raise ValueError(f"未知的 AI: {ai_name}，可选: {', '.join(CONFIG.keys())}, glm-5")

    client = AsyncOpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
    model = cfg.get("model") or cfg.get("text_model", "")
    return client, model, cfg["label"]


async def call_ai(
    ai_name: str,
    messages: list[dict],
    model_override: str = None,
    temperature: float = None,
    max_tokens: int = 4096,
    max_retries: int = 0,
) -> str:
    """调用 AI，返回文本响应。支持自动重试（网络错误、限流、服务端错误）。"""
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            client, model, label = get_client(ai_name)
            model = model_override or model

            # 使用 AI 专属的 temperature（如果调用方没有显式指定）
            if temperature is None:
                if ai_name == "glm-5":
                    temperature = 0.7  # GLM-5 走 DashScope，用默认值
                else:
                    temperature = CONFIG[ai_name].get("temperature", 0.7)

            if attempt > 0:
                logger.info(f"🔄 重试第 {attempt} 次: {label} ({ai_name})")
            else:
                logger.info(f"Calling {label} ({ai_name}) with model {model}, temperature={temperature}")

            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""
            finish_reason = resp.choices[0].finish_reason
            if finish_reason == "length":
                logger.warning(f"{label} ({ai_name}) 响应被截断！(finish_reason=length, max_tokens={max_tokens})")
                content += "\n\n⚠️ [响应被截断，内容不完整]"

            # Token 用量追踪
            usage_info = ""
            if resp.usage:
                pt, ct, tt = resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens
                logger.info(f"{label} responded: {len(content)} chars, tokens: {pt}+{ct}={tt}")
                usage_info = f"\n> 📊 Token 用量：输入 {pt} + 输出 {ct} = {tt}"
            else:
                logger.info(f"{label} responded with {len(content)} chars")

            return content + usage_info

        except Exception as e:
            last_error = e
            is_retryable = False

            # 判断是否可重试（字符串匹配 + OpenAI 异常类型双重检测）
            error_str = str(e).lower()
            if any(kw in error_str for kw in [
                'timeout', 'connection', 'rate_limit', 'rate limit',
                'server_error', 'server error', 'internal_server',
                '503', '502', '504', '429', 'overloaded', 'capacity',
            ]):
                is_retryable = True

            try:
                from openai import (
                    APITimeoutError, APIConnectionError, RateLimitError,
                    InternalServerError,
                )
                if isinstance(e, (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)):
                    is_retryable = True
            except ImportError:
                pass

            if is_retryable and attempt < max_retries:
                wait = 2 ** attempt  # 1s, 2s, 4s, 8s...
                logger.warning(f"{ai_name} 调用失败（可重试），{wait}s 后重试 ({attempt + 1}/{max_retries}): {e}")
                await asyncio.sleep(wait)
            else:
                logger.error(f"{ai_name} 调用失败: {e}")
                return f"❌ {ai_name} 调用失败: {str(e)}"

    logger.error(f"{ai_name} 重试 {max_retries} 次后仍然失败: {last_error}")
    return f"❌ {ai_name} 重试 {max_retries} 次后仍然失败: {str(last_error)}"


def format_discussion_log(discussion: dict, roles_map: dict) -> str:
    """将多轮讨论记录格式化为可读的 Markdown 文本（按轮次交叉排列，轮内随机顺序）。"""
    parts = []
    participants = list(discussion.keys())
    num_rounds = max((len(rounds) for rounds in discussion.values()), default=0)

    for r in range(num_rounds):
        parts.append(f"\n### 🔄 第 {r + 1} 轮\n")
        # 轮内随机排列，避免固定顺序导致末尾参与者系统性被截断
        shuffled = list(participants)
        random.shuffle(shuffled)
        for ai_name in shuffled:
            if r < len(discussion[ai_name]):
                label = roles_map.get(ai_name, ai_name)
                parts.append(f"**{label}（{ai_name}）：**\n\n{discussion[ai_name][r]}\n")
    return "\n".join(parts)


def build_other_responses(discussion: dict, ai_name: str, round_idx: int) -> str:
    """收集上一轮其他 AI 的发言，供当前 AI 参考。"""
    parts = []
    for other_name, rounds in discussion.items():
        if other_name == ai_name:
            continue
        if round_idx < len(rounds):
            parts.append(f"### {other_name} 的发言：\n{rounds[round_idx]}")
    return "\n\n".join(parts) if parts else "（暂无其他专家发言）"


def compress_discussion_for_summary(discussion: dict, roles_map: dict, max_chars_per_speaker: int = 2500) -> str:
    """压缩讨论记录用于主持人总结，避免 prompt 超出上下文窗口。"""
    parts = []
    for ai_name, rounds in discussion.items():
        label = roles_map.get(ai_name, ai_name)
        parts.append(f"\n### {label}（{ai_name}）\n")
        for i, response in enumerate(rounds, 1):
            if len(response) > max_chars_per_speaker:
                truncated = response[:max_chars_per_speaker] + f"\n\n...（已截断，原文共 {len(response)} 字符）"
            else:
                truncated = response
            parts.append(f"**第 {i} 轮：**\n\n{truncated}\n")
    return "\n".join(parts)


# ============================================================
# 执行阶段辅助函数
# ============================================================

def parse_task_json(text: str) -> list[dict]:
    """从 AI 返回文本中提取 JSON 数组。兼容纯 JSON、Markdown 代码块、带前缀文本。"""
    import re

    # 尝试匹配 Markdown 代码块中的 JSON 数组
    code_block_match = re.search(r'```(?:json)?\s*(\[[\s\S]*?\])\s*```', text)
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1))
        except json.JSONDecodeError:
            pass

    # 尝试匹配文本中第一个 JSON 数组
    array_match = re.search(r'\[[\s\S]*\]', text)
    if array_match:
        try:
            return json.loads(array_match.group(0))
        except json.JSONDecodeError:
            pass

    logger.warning("无法从拆解响应中解析 JSON 数组")
    return []


# 编码阶段各 AI 的擅长领域描述（用于拆解 prompt 中的动态分配）
CODER_STRENGTHS = {
    "deepseek": "架构设计、数据库模型、API 接口设计、配置文件、部署脚本、后端基础设施",
    "qwen": "前端页面、HTML/CSS/JavaScript、UI 组件、数据可视化图表、用户体验、模板引擎",
    "kimi": "核心业务逻辑、复杂算法实现、数据处理管道、性能优化、后端服务、系统集成",
}


def get_decomposer(participants: list[str]) -> str:
    """选择拆解师：优先 deepseek，否则 kimi，否则第一个参与者。"""
    for preferred in ("deepseek", "kimi"):
        if preferred in participants:
            return preferred
    return participants[0] if participants else "deepseek"


def get_integrator(participants: list[str]) -> str:
    """选择集成师：优先 kimi，否则 deepseek，否则第一个参与者。"""
    for preferred in ("kimi", "deepseek"):
        if preferred in participants:
            return preferred
    return participants[0] if participants else "kimi"


def get_reviewers(participants: list[str]) -> list[str]:
    """返回可用的审查者列表（只审查不编码的 AI）。"""
    candidates = ["stepfun", "glm-5"]
    return [r for r in candidates if r in participants]


def get_coders(participants: list[str]) -> list[str]:
    """返回可编码的 AI 列表。"""
    return [p for p in participants if p in CODER_STRENGTHS]


def format_execution_log(
    sub_tasks: list[dict],
    code_results: list[str],
    integrated_code: str,
    review_results: list[tuple[str, str]],
) -> str:
    """将执行阶段的结果格式化为 Markdown。"""
    parts = ["\n## 🚀 执行阶段：并行编码\n"]

    # 任务分配表
    parts.append("### 📋 任务分配\n")
    parts.append("| # | 子任务 | 负责 AI | 输出文件 |")
    parts.append("|---|--------|---------|----------|")
    for i, task in enumerate(sub_tasks, 1):
        name = task.get("name", f"子任务{i}")
        ai = task.get("assigned_ai", "unknown")
        fname = task.get("file_name", "N/A")
        parts.append(f"| {i} | {name} | **{ai}** | `{fname}` |")
    parts.append("")

    # 各模块代码
    parts.append("### 💻 各模块代码\n")
    for i, (task, code) in enumerate(zip(sub_tasks, code_results), 1):
        name = task.get("name", f"子任务{i}")
        ai = task.get("assigned_ai", "unknown")
        parts.append(f"#### 模块 {i}：{name}（{ai}）\n")
        parts.append(f"{code}\n")

    # 集成代码
    parts.append("### 🔗 集成代码\n")
    parts.append(f"{integrated_code}\n")

    # 审查报告
    if review_results:
        parts.append("### 🔍 代码审查\n")
        for reviewer_name, review in review_results:
            label = reviewer_name.upper()
            parts.append(f"#### {label} 审查\n")
            parts.append(f"{review}\n")

    return "\n".join(parts)


def get_moderator(participants: list[str]) -> str:
    """选择主持人：优先 deepseek，否则第一个可用的。"""
    if "deepseek" in participants:
        return "deepseek"
    return participants[0] if participants else "deepseek"


# ============================================================
# Tool 1: qwen_vision — Qwen 看图
# ============================================================
@mcp.tool()
async def qwen_vision(image_url: str, question: str) -> str:
    """
    用 Qwen VL 模型分析图片内容。

    Args:
        image_url: 图片 URL（支持公网可访问的 HTTP/HTTPS 链接）
        question: 你想问这张图片的问题

    Returns:
        Qwen 对图片的分析回答
    """
    client, model, label = get_client("qwen")
    vision_model = CONFIG["qwen"]["vision_model"]

    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": question},
        ],
    }]
    return await call_ai("qwen", messages, model_override=vision_model)


# ============================================================
# Tool 2: kimi_review — Kimi 审查代码
# ============================================================
@mcp.tool()
async def kimi_review(code: str, focus: str = "找出 bug 和优化点") -> str:
    """
    用 Kimi 审查代码，找出问题并给出改进建议。

    Args:
        code: 待审查的代码
        focus: 审查重点（默认：找出 bug 和优化点）

    Returns:
        Kimi 的代码审查报告
    """
    prompt = f"""你是一位资深代码审查专家。请审查以下代码，重点关注：{focus}。

审查要求：
1. 逐段分析代码逻辑
2. 标注具体的问题行/段
3. 给出修改建议和优化后的代码
4. 按严重程度排序（🔴 严重 / 🟡 建议 / 🟢 优化）

代码：
```
{code}
```"""
    messages = [{"role": "user", "content": prompt}]
    return await call_ai("kimi", messages)


# ============================================================
# Tool 3: deepseek_reason — DeepSeek 深度推理
# ============================================================
@mcp.tool()
async def deepseek_reason(question: str, context: str = "") -> str:
    """
    用 DeepSeek 进行深度推理分析。

    Args:
        question: 需要推理的问题
        context: 可选的上下文信息

    Returns:
        DeepSeek 的推理结果
    """
    prompt = question
    if context:
        prompt = f"背景信息：\n{context}\n\n问题：\n{question}"

    messages = [
        {"role": "system", "content": "你是一位资深架构师，擅长深度推理和系统设计。请逐步思考、条理清晰地回答。"},
        {"role": "user", "content": prompt},
    ]
    return await call_ai("deepseek", messages)


# ============================================================
# Tool 4: stepfun_verify — StepFun 验证结论
# ============================================================
@mcp.tool()
async def stepfun_verify(claim: str, evidence: str = "") -> str:
    """
    用 StepFun 从反面验证一个结论是否成立。

    Args:
        claim: 待验证的结论/断言
        evidence: 可选的支撑依据

    Returns:
        StepFun 的验证报告（挑战→分析→结论）
    """
    prompt = f"""你是一位严谨的验证专家。请从反面审视以下断言，试图找出其漏洞。

断言：{claim}"""
    if evidence:
        prompt += f"\n\n支撑依据：{evidence}"

    prompt += """

请按以下结构输出：
1. **逻辑审查**：推理链条是否有跳跃或漏洞？
2. **边界条件**：在哪些场景下这个结论不成立？
3. **反例构造**：尝试构造反例
4. **最终评判**：✅ 成立 / ⚠️ 部分成立 / ❌ 不成立，并说明理由"""
    messages = [{"role": "user", "content": prompt}]
    return await call_ai("stepfun", messages)


# ============================================================
# Tool 5: ai_chat — 自由对话
# ============================================================
@mcp.tool()
async def ai_chat(ai: str, message: str) -> str:
    """
    直接跟任意一个 AI 自由对话，不受特定用途限制。

    Args:
        ai: AI 名称，可选: deepseek, qwen, kimi, stepfun, glm-5
        message: 你想说的话或问的问题

    Returns:
        AI 的回复

    Examples:
        - "让 DeepSeek 解释这段代码的设计思路"
        - "让 Kimi 写一个 Python 脚本"
        - "让 GLM-5 对比 REST 和 GraphQL"
    """
    if ai not in CONFIG and ai != "glm-5":
        return f"❌ 未知的 AI: {ai}，可选: {', '.join(CONFIG.keys())}, glm-5"

    _, _, label = get_client(ai)
    messages = [{"role": "user", "content": message}]
    response = await call_ai(ai, messages)
    return f"## 💬 与 {label}（{ai}）对话\n\n{response}"


# ============================================================
# Tool 6: ai_pipeline — 串联接力 (A→B→C)
# ============================================================
@mcp.tool()
async def ai_pipeline(task: str, steps: str, image_url: str = "", max_retries: int = 0) -> str:
    """
    按顺序调用多个 AI，每个 AI 看到上一个的输出后继续干活。
    某步失败时不中断 pipeline，将错误信息传递给下一步继续。

    Args:
        task: 任务描述
        steps: 接力顺序，格式如 "deepseek→kimi" 或 "qwen→deepseek→stepfun"
        image_url: 可选，当第一步是 qwen 且需要看图时传入
        max_retries: 每步失败最大重试次数（默认 0，不重试）

    Returns:
        完整接力记录 + 最终输出

    Examples:
        - steps="deepseek→kimi" → DeepSeek 写代码 → Kimi 审查
        - steps="qwen→deepseek→stepfun" → 看图 → 推理 → 验证
        - steps="deepseek→kimi→stepfun" max_retries=2 → 每步失败最多重试 2 次
    """
    ai_list = [s.strip() for s in steps.split("→") if s.strip()]
    if len(ai_list) < 2:
        return "❌ steps 格式错误。请使用 → 连接至少 2 个 AI，例如：deepseek→kimi"

    for ai_name in ai_list:
        if ai_name not in CONFIG and ai_name != "glm-5":
            return f"❌ 未知的 AI: {ai_name}，可选: {', '.join(CONFIG.keys())}, glm-5"

    logger.info(f"Pipeline: {' → '.join(ai_list)}, task: {task[:50]}...")

    outputs = []  # [(ai_name, response), ...]
    previous_output = ""

    for i, ai_name in enumerate(ai_list):
        _, _, label = get_client(ai_name)

        if i == 0:
            # 第一步
            if ai_name == "qwen" and image_url:
                # 看图模式
                client, model, _ = get_client("qwen")
                vision_model = CONFIG["qwen"]["vision_model"]
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": task},
                    ],
                }]
                resp = await call_ai("qwen", messages, model_override=vision_model, max_retries=max_retries)
            else:
                prompt = f"任务：{task}\n\n请完成你的部分，给出详细的分析和输出。"
                messages = [{"role": "user", "content": prompt}]
                resp = await call_ai(ai_name, messages, max_retries=max_retries)
        else:
            # 后续步骤：看到上一步的输出（包括错误信息）
            prev_label = outputs[-1][2] if len(outputs) > 0 else ""
            prev_ai = outputs[-1][0] if len(outputs) > 0 else ""
            prompt = f"""原始任务：{task}

上一步（{prev_label} / {prev_ai}）的输出：
---
{previous_output}
---

请基于以上信息，从你的专业角度继续完成工作。如果上一步的输出包含错误信息，请尝试独立完成该部分。"""
            messages = [{"role": "user", "content": prompt}]
            resp = await call_ai(ai_name, messages, max_retries=max_retries)

        outputs.append((ai_name, resp, label))
        previous_output = resp

    # 构建输出
    result_parts = [f"## 🔗 AI 串联接力：{' → '.join(ai_list)}\n"]
    result_parts.append(f"**任务：** {task}\n")

    for i, (name, resp, label) in enumerate(outputs, 1):
        result_parts.append(f"\n### 第 {i} 步：{label}（{name}）\n")
        result_parts.append(resp)
        result_parts.append("\n")

    result_parts.append(f"\n---\n### ✅ 最终输出（{outputs[-1][2]}）\n")
    result_parts.append(outputs[-1][1])

    return "\n".join(result_parts)


# ============================================================
# Tool 7: ai_panel — 圆桌讨论 ⭐（核心功能）
# ============================================================
@mcp.tool()
async def ai_panel(
    topic: str,
    participants: str = "deepseek,qwen,kimi,stepfun,glm-5",
    rounds: int = 2,
    roles: str = "{}",
    save_to: str = "",
    max_tokens_per_speaker: int = 8192,
    execute: bool = False,
    max_tokens_per_coder: int = 16384,
) -> str:
    """
    发起 AI 圆桌讨论。多个 AI 围绕话题进行多轮辩论，最后给出综合方案。
    启用 execute=True 时，讨论结束后自动拆解任务、并行编码、集成审查。

    Args:
        topic: 讨论话题
        participants: 参与讨论的 AI，逗号分隔。默认全部：deepseek,qwen,kimi,stepfun,glm-5
        rounds: 讨论轮数，默认 2 轮。第 1 轮各自独立出方案，后续轮次互相回应
        roles: JSON 格式的自定义角色定义，如 '{"deepseek":"架构师","kimi":"程序员"}'。不传则使用默认角色
        save_to: 可选，将讨论报告保存到指定文件路径。建议长讨论使用此参数防止截断
        max_tokens_per_speaker: 每位专家每轮发言的最大 token 数，默认 8192。主持人总结使用双倍
        execute: 是否在讨论后执行编码阶段。默认 False。开启后自动拆解→并行编码→集成→审查
        max_tokens_per_coder: 编码阶段每位 AI 的最大 token 数，默认 16384

    Returns:
        完整讨论记录 + 最终综合方案（共识点 / 分歧点 / 最终建议）
        如果 execute=True，额外包含：任务分配、各模块代码、集成代码、审查报告

    Examples:
        - "用 ai_panel 讨论这个需求的系统架构方案"
        - "ai_panel topic='微服务拆分方案' participants='deepseek,kimi,stepfun' rounds=3"
        - "ai_panel topic='数据库选型' save_to='~/reports/db-decision.md'"
        - "ai_panel topic='写一个 Flask TODO 应用' rounds=1 execute=True"
    """
    # 解析参数
    participant_list = [p.strip() for p in participants.split(",") if p.strip()]
    if not participant_list:
        return "❌ participants 不能为空"

    # 验证 participants
    for ai_name in participant_list:
        if ai_name not in CONFIG and ai_name != "glm-5":
            return f"❌ 未知的 AI: {ai_name}，可选: {', '.join(CONFIG.keys())}, glm-5"

    # 解析自定义角色
    try:
        custom_roles = json.loads(roles) if roles else {}
    except json.JSONDecodeError:
        return f"❌ roles 参数 JSON 格式错误: {roles}"

    # 合并角色
    roles_map = {**DEFAULT_ROLES, **custom_roles}

    logger.info(
        f"Panel discussion: topic='{topic[:50]}...', "
        f"participants={participant_list}, rounds={rounds}"
    )

    # 提前确定主持人并初始化持久化文件
    moderator = get_moderator(participant_list)
    save_path = None
    if save_to:
        save_path = os.path.expanduser(save_to)
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        # 写入文件头
        header = f"""# 🤝 AI 圆桌讨论报告

**话题：** {topic}
**参与专家：** {', '.join(f'{roles_map.get(n, n)}（{n}）' for n in participant_list)}
**讨论轮数：** {rounds} 轮
**主持人：** {roles_map.get(moderator, moderator)}（{moderator}）

---

## 讨论记录
"""
        with open(save_path, "w", encoding="utf-8") as _f:
            _f.write(header)
        logger.info(f"讨论报告将逐轮保存到: {save_path}")

    # discussion[ai_name] = [round1_response, round2_response, ...]
    discussion: dict[str, list[str]] = {name: [] for name in participant_list}

    # ---------- 第 1 轮：各自独立出方案 ----------
    logger.info("=== Round 1: 独立方案 ===")

    async def round1(ai_name: str) -> str:
        role_desc = roles_map.get(ai_name, ai_name)
        prompt = f"""你是一位{role_desc}。

现在有一个需要讨论的话题，请你从你的专业角度出发，给出独立的分析和方案。

话题：{topic}

要求：
1. 从你的专业领域深入分析
2. 给出具体、可操作的方案或建议
3. 不要泛泛而谈，要具体到技术选型、实现路径、关键决策点
4. 格式清晰，便于其他专家阅读和回应"""
        messages = [{"role": "user", "content": prompt}]
        return await call_ai(ai_name, messages, max_tokens=max_tokens_per_speaker)

    round1_results = await asyncio.gather(*[round1(name) for name in participant_list])
    for ai_name, resp in zip(participant_list, round1_results):
        discussion[ai_name].append(resp)

    total_chars_r1 = sum(len(r) for r in round1_results)
    logger.info(f"Round 1 完成，共 {total_chars_r1} 字符")

    # 逐轮持久化：第 1 轮写入文件
    if save_path:
        with open(save_path, "a", encoding="utf-8") as _f:
            _f.write(f"\n### 🔄 第 1 轮\n")
            shuffled = list(participant_list)
            random.shuffle(shuffled)
            for ai_name in shuffled:
                label = roles_map.get(ai_name, ai_name)
                _f.write(f"**{label}（{ai_name}）：**\n\n{discussion[ai_name][0]}\n")

    # ---------- 后续轮次：互相回应 ----------
    for r in range(2, rounds + 1):
        logger.info(f"=== Round {r}: 互相回应 ===")

        async def round_n(ai_name: str) -> str:
            role_desc = roles_map.get(ai_name, ai_name)

            # 收集其他 AI 上一轮的发言
            others = build_other_responses(discussion, ai_name, r - 2)
            # 收集自己上一轮的发言
            my_previous = discussion[ai_name][-1]

            prompt = f"""你是一位{role_desc}。

关于话题「{topic}」，现在进入了第 {r} 轮讨论。以下是其他专家在第 {r-1} 轮的发言：

{others}

你上一轮的观点是：
---
{my_previous}
---

请对其他专家的观点进行回应：
1. **同意**：你同意哪些观点？为什么？是否要强调或补充？
2. **反驳**：你不同意哪些观点？你的理由是什么？请给出具体的论据。
3. **修正**：基于他人的意见，你的方案需要做哪些调整？
4. **新发现**：有没有之前遗漏的角度或问题？"""
            messages = [{"role": "user", "content": prompt}]
            return await call_ai(ai_name, messages, max_tokens=max_tokens_per_speaker)

        round_results = await asyncio.gather(
            *[round_n(name) for name in participant_list]
        )
        for ai_name, resp in zip(participant_list, round_results):
            discussion[ai_name].append(resp)

        total_chars = sum(len(r) for r in round_results)
        logger.info(f"Round {r} 完成，共 {total_chars} 字符")

        # 逐轮持久化
        if save_path:
            with open(save_path, "a", encoding="utf-8") as _f:
                _f.write(f"\n### 🔄 第 {r} 轮\n")
                shuffled = list(participant_list)
                random.shuffle(shuffled)
                for ai_name in shuffled:
                    label = roles_map.get(ai_name, ai_name)
                    _f.write(f"**{label}（{ai_name}）：**\n\n{discussion[ai_name][r-1]}\n")

    # ---------- 最终总结：主持人综合 ----------
    logger.info("=== 最终总结 ===")
    # moderator 已在上述提前计算
    _, _, moderator_label = get_client(moderator)

    # 使用压缩版讨论记录，避免 prompt 超出上下文窗口
    compressed_log = compress_discussion_for_summary(discussion, roles_map)

    summary_prompt = f"""你作为本次圆桌讨论的主持人，请对以下全部讨论进行综合总结。

## 话题
{topic}

## 全部讨论记录（已压缩长发言）
{compressed_log}

请严格按以下结构输出最终综合方案：

### 🟢 共识点

用表格呈现所有专家达成一致的核心观点：

| # | 共识观点 | 支持专家 | 重要程度 |
|---|---------|---------|---------|
| 1 | 具体共识 | 专家列表 | 🔴核心 / 🟡重要 / 🟢补充 |

### 🟡 分歧点与立场矩阵

| 分歧议题 | 观点A（支持者） | 观点B（支持者） | 能否调和？ |
|---------|---------------|---------------|----------|
| 具体议题 | 观点+支持者 | 观点+支持者 | ✅是 / ⚠️部分 / ❌否 |

### 🔴 风险与注意事项
按严重程度排序（🔴致命 > 🟡严重 > 🟢一般），每个风险说明：触发条件、影响范围、缓解措施。

### ✅ 最终建议
综合各方观点，给出最终的行动方案：
- **推荐方案**：具体描述
- **关键技术选型**：明确的技术栈选择及理由
- **实施步骤**：分阶段执行计划
- **需要进一步确认的事项**：悬而未决、需要外部输入的问题"""

    messages = [{"role": "user", "content": summary_prompt}]
    summary = await call_ai(moderator, messages, max_tokens=max_tokens_per_speaker * 2)
    logger.info(f"主持人总结完成，共 {len(summary)} 字符")

    # ---------- 执行阶段：拆解 → 并行编码 → 集成 → 审查 ----------
    execution_log = ""
    if execute:
        logger.info("=== 执行阶段：开始 ===")
        coders = get_coders(participant_list)
        reviewers = get_reviewers(participant_list)
        decomposer = get_decomposer(participant_list)
        integrator = get_integrator(participant_list)

        if not coders:
            execution_log = "\n> ⚠️ 执行阶段跳过：参与者中没有可编码的 AI（需要 deepseek/qwen/kimi 中至少一个）\n"
        else:
            # Step 1: 拆解任务
            logger.info(f"Step 1/4: {decomposer} 拆解任务...")
            coder_info = "\n".join(
                f"- **{name}**：{CODER_STRENGTHS.get(name, '通用编码')}"
                for name in coders
            )

            decompose_prompt = f"""你是一位资深架构师。请将以下技术方案拆解为可并行执行的编码子任务。

## 技术方案
{summary}

## 可用开发人员及其擅长领域
{coder_info}

## 原始需求
{topic}

## 要求
1. 拆解为 2-5 个独立子任务，每个可由一人独立完成，互不阻塞
2. 每个子任务必须有清晰的输入/输出接口，确保后续能无缝集成
3. 根据各开发人员的擅长领域，合理分配子任务
4. 每个子任务指定一个输出文件名
5. 输出严格 JSON 数组格式（不要有其他解释文字）：

```json
[
  {{
    "name": "子任务名称",
    "description": "详细描述，包括技术选型、关键实现点",
    "assigned_ai": "{coders[0]}",
    "interface": "输入和输出接口约定（函数签名、数据格式、API 契约）",
    "file_name": "输出文件名（含扩展名）"
  }}
]
```"""

            decomposition = await call_ai(decomposer, [{"role": "user", "content": decompose_prompt}], max_tokens=8192)
            sub_tasks = parse_task_json(decomposition)

            if not sub_tasks:
                execution_log = f"\n## 🚀 执行阶段\n\n> ⚠️ 任务拆解失败，无法解析 JSON。{decomposer} 原始响应：\n\n{decomposition}\n"
            else:
                logger.info(f"拆解完成：{len(sub_tasks)} 个子任务 → {[t.get('assigned_ai','?') for t in sub_tasks]}")

                # Step 2: 并行编码
                logger.info("Step 2/4: 并行编码...")

                async def code_sub_task(task: dict) -> tuple:
                    ai = task.get("assigned_ai", coders[0])
                    if ai not in coders:
                        ai = coders[0]
                    _, _, label = get_client(ai)

                    prompt = f"""你是一位{label}。请完成以下编码任务。

## 任务名
{task.get('name', '未命名')}

## 详细描述
{task.get('description', '无描述')}

## 接口约定
{task.get('interface', '无特殊约定')}

## 原始需求上下文
{topic}

## 要求
1. 输出完整、可直接运行的代码
2. 加上必要的注释说明
3. 严格遵守接口约定，确保能与其他模块集成
4. 代码开头标注文件名：`# {task.get('file_name', 'code')}`
5. 如有外部依赖，在代码注释中注明安装命令"""
                    try:
                        code = await call_ai(ai, [{"role": "user", "content": prompt}], max_tokens=max_tokens_per_coder)
                        return task, code
                    except Exception as e:
                        logger.error(f"子任务 {task.get('name')} ({ai}) 失败: {e}")
                        return task, f"❌ 编码失败: {str(e)}"

                coding_results = await asyncio.gather(*[code_sub_task(t) for t in sub_tasks])
                logger.info(f"编码完成：{len(coding_results)} 个模块")

                # Step 3: 集成
                logger.info(f"Step 3/4: {integrator} 集成代码...")
                _, _, integrator_label = get_client(integrator)

                modules_parts = []
                for i, (task, code) in enumerate(coding_results, 1):
                    modules_parts.append(
                        f"### 模块 {i}：{task.get('name', '?')}\n"
                        f"接口约定：{task.get('interface', 'N/A')}\n"
                        f"文件名：{task.get('file_name', 'N/A')}\n\n"
                        f"{code}"
                    )
                modules_text = "\n\n---\n\n".join(modules_parts)

                integrate_prompt = f"""你是一位资深代码集成工程师。请将以下并行开发的模块合并为一个完整项目。

## 原始需求
{topic}

## 模块代码
{modules_text}

## 要求
1. 检查各模块接口是否一致，不一致之处请修正
2. 合并为一个完整、可直接运行的项目
3. 补充缺失的胶水代码（main 入口、配置文件、requirements.txt 等）
4. 每个文件用 `# ===== 文件名 =====` 标注开头
5. 最后附上运行说明（安装依赖 + 启动命令）"""
                integrated_code = await call_ai(integrator, [{"role": "user", "content": integrate_prompt}], max_tokens=max_tokens_per_coder)
                logger.info(f"集成完成，共 {len(integrated_code)} 字符")

                # Step 4: 并行审查
                review_results = []
                if reviewers:
                    logger.info(f"Step 4/4: 并行审查（{', '.join(reviewers)}）...")

                    async def review_code(reviewer: str) -> tuple:
                        _, _, label = get_client(reviewer)

                        if reviewer == "stepfun":
                            focus = """请从以下角度审查：
1. **安全漏洞**：注入攻击、权限问题、敏感信息泄露
2. **逻辑缺陷**：边界条件、空值处理、异常路径
3. **并发/资源问题**：竞态条件、资源泄漏"""
                        else:
                            focus = """请从以下角度审查：
1. **可维护性**：代码结构是否清晰、是否易于修改
2. **可扩展性**：架构是否支持未来扩展
3. **用户体验**：错误提示、交互流程
4. **遗漏场景**：是否有未覆盖的边界情况
5. **与其他 AI 视角不同的独到发现**"""

                        review_prompt = f"""你是一位资深代码审查专家。请审查以下集成代码。

## 原始需求
{topic}

## 集成代码
{integrated_code}

{focus}

## 输出格式
按严重程度排序：
- 🔴 严重问题（必须修复）
- 🟡 改进建议（建议修复）
- 🟢 优化建议（锦上添花）

每个问题标注：位置、问题描述、修复建议"""
                        try:
                            review = await call_ai(reviewer, [{"role": "user", "content": review_prompt}], max_tokens=8192)
                            return reviewer, review
                        except Exception as e:
                            logger.error(f"{reviewer} 审查失败: {e}")
                            return reviewer, f"❌ 审查失败: {str(e)}"

                    review_results = await asyncio.gather(*[review_code(r) for r in reviewers])
                    logger.info(f"审查完成：{len(review_results)} 份报告")
                else:
                    logger.info("Step 4/4: 跳过审查（参与者中无 stepfun/glm-5）")

                # 组装执行阶段输出
                code_list = [code for _, code in coding_results]
                execution_log = format_execution_log(sub_tasks, code_list, integrated_code, review_results)

                # 追加到持久化文件
                if save_path and execution_log:
                    try:
                        with open(save_path, "a", encoding="utf-8") as _f:
                            _f.write(execution_log)
                    except Exception as e:
                        logger.error(f"执行阶段写入文件失败: {e}")

                logger.info("=== 执行阶段：完成 ===")

    # ---------- 组装最终输出 ----------
    full_log = format_discussion_log(discussion, roles_map)

    result = f"""# 🤝 AI 圆桌讨论报告

**话题：** {topic}
**参与专家：** {', '.join(f'{roles_map.get(n, n)}（{n}）' for n in participant_list)}
**讨论轮数：** {rounds} 轮
**主持人：** {roles_map.get(moderator, moderator)}（{moderator}）

---

## 讨论记录

{full_log}

---

## 📋 最终综合方案（主持人：{moderator_label}）

{summary}
{execution_log}
"""
    # 持久化保存（已在上面逐轮写入讨论记录，这里追加总结）
    if save_path:
        try:
            with open(save_path, "a", encoding="utf-8") as _f:
                _f.write(f"\n---\n\n## 📋 最终综合方案（主持人：{moderator_label}）\n\n{summary}\n")
            result += f"\n\n> 💾 完整讨论记录已保存到: {save_path}"
            logger.info(f"Report saved to {save_path}")
        except Exception as e:
            result += f"\n\n> ⚠️ 保存失败: {e}"
            logger.error(f"Failed to save report: {e}")

    return result


# ============================================================
# Tool 8: ai_evaluate — 多模型评估 🆕
# ============================================================
@mcp.tool()
async def ai_evaluate(
    question: str,
    models: str = "deepseek,qwen,kimi",
    judge_model: str = "stepfun",
    dimensions: str = "",
) -> str:
    """
    将同一个问题发给多个 AI，然后由评判 AI 从多维度打分排名。
    适合选型决策、方案对比、多角度审视同一问题。

    Args:
        question: 要评估的问题/任务
        models: 参与评估的 AI，逗号分隔。默认 deepseek,qwen,kimi
        judge_model: 负责评分的 AI，默认 stepfun
        dimensions: 自定义评估维度，逗号分隔。默认：准确性,全面性,逻辑性,创新性

    Returns:
        各 AI 的答案 + 评分矩阵 + 排名 + 综合建议

    Examples:
        - "ai_evaluate question='Python 和 Go 哪个更适合微服务'"
        - "ai_evaluate models='deepseek,kimi,stepfun' question='设计一个用户认证系统'"
    """
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    if len(model_list) < 2:
        return "❌ 至少需要 2 个 AI 参与评估"

    for m in model_list + [judge_model]:
        if m not in CONFIG and m != "glm-5":
            return f"❌ 未知的 AI: {m}，可选: {', '.join(CONFIG.keys())}, glm-5"

    if not dimensions:
        dims = ["准确性", "全面性", "逻辑性", "创新性"]
    else:
        dims = [d.strip() for d in dimensions.split(",") if d.strip()]
        if len(dims) < 2:
            return "❌ 至少需要 2 个评估维度"

    logger.info(f"Evaluate: {len(model_list)} models on '{question[:50]}...'")

    # Step 1: 并行问所有 AI
    async def ask_one(ai_name: str):
        _, _, label = get_client(ai_name)
        resp = await call_ai(ai_name, [{"role": "user", "content": question}])
        return ai_name, resp, label

    results = await asyncio.gather(*[ask_one(m) for m in model_list])

    # Step 2: 评判 AI 打分
    answers_text = ""
    for i, (name, resp, label) in enumerate(results, 1):
        truncated = resp[:3000] + ("\n...（已截断）" if len(resp) > 3000 else "")
        answers_text += f"\n### AI {i}：{label}（{name}）\n{truncated}\n"

    dims_str = "、".join(dims)
    judge_prompt = f"""你是一位公正的 AI 评审专家。以下 {len(model_list)} 个 AI 对同一个问题给出了答案，请从 {dims_str} 等维度打分。

## 问题
{question}

## 各 AI 的答案
{answers_text}

## 评分要求
1. 每个维度 1-10 分（10 分为最优）
2. 客观公正，不受答案长度或语气影响
3. 给出每个 AI 的总体排名
4. 简要说明各 AI 的优劣势

## 输出格式
请严格按以下格式输出：

### 📊 评分矩阵

| AI | {" | ".join(dims)} | 均分 |
|----|{"|".join(["---"] * (len(dims) + 1))}|
| AI名称 | 分数 | ... | 均分 |

### 🏆 排名
1. **第1名**：AI名称 — 核心理由
2. **第2名**：...

### 💡 综合建议
（哪个答案最值得采纳？是否需要综合多个答案的优点？）"""

    judgement = await call_ai(judge_model, [{"role": "user", "content": judge_prompt}], max_tokens=4096)

    # Step 3: 组装输出
    _, _, judge_label = get_client(judge_model)

    parts = ["# 🏆 AI 多模型评估报告\n"]
    parts.append(f"**问题：** {question}\n")
    parts.append(f"**参评模型：** {', '.join(f'{r[2]}（{r[0]}）' for r in results)}\n")
    parts.append(f"**评判：** {judge_label}（{judge_model}）\n")
    parts.append(f"**评估维度：** {dims_str}\n")
    parts.append("\n---\n")

    for i, (name, resp, label) in enumerate(results, 1):
        parts.append(f"\n## 📝 答案 {i}：{label}（{name}）\n\n{resp}\n")

    parts.append(f"\n---\n\n## 📊 评判结果（{judge_label}）\n\n{judgement}\n")

    return "\n".join(parts)


# ============================================================
# Tool 9: ai_debate — 一对一辩论
# ============================================================
@mcp.tool()
async def ai_debate(
    topic: str,
    pro: str = "deepseek",
    con: str = "stepfun",
    rounds: int = 2,
    save_to: str = "",
) -> str:
    """
    两个 AI 进行一对一结构化辩论。适合做技术选型等有二义性的决策。

    Args:
        topic: 辩论话题/命题
        pro: 正方 AI（默认 deepseek）
        con: 反方 AI（默认 stepfun）
        rounds: 辩论轮数（默认 2）
        save_to: 可选，将辩论记录保存到指定文件路径

    Returns:
        辩论记录 + 裁判点评

    Examples:
        - "ai_debate topic='用 Redis 还是 Kafka 做消息队列'"
        - "ai_debate topic='单体还是微服务' pro='deepseek' con='kimi' rounds=3"
    """
    for ai_name in [pro, con]:
        if ai_name not in CONFIG and ai_name != "glm-5":
            return f"❌ 未知的 AI: {ai_name}，可选: {', '.join(CONFIG.keys())}, glm-5"

    if pro == con:
        return "❌ 正反方不能是同一个 AI"

    _, _, pro_label = get_client(pro)
    _, _, con_label = get_client(con)

    logger.info(f"Debate: {pro} (pro) vs {con} (con), topic: {topic[:50]}...")

    pro_rounds: list[str] = []
    con_rounds: list[str] = []

    # ---------- 第 1 轮：开篇立论 ----------
    logger.info("=== Round 1: 开篇立论 ===")

    # 正方先发言
    pro_prompt = f"""你作为正方，支持以下命题，请进行开篇立论。

命题：{topic}

要求：
1. 明确你的核心立场
2. 给出 3-5 个核心论据
3. 每个论据要有具体的理由和例子
4. 结构清晰，便于对方反驳"""
    pro_opening = await call_ai(pro, [{"role": "user", "content": pro_prompt}])
    pro_rounds.append(pro_opening)

    # 反方看到正方发言后回应
    con_prompt = f"""你作为反方，反对以下命题。以下是正方（{pro_label}）刚才的立论：

---
{pro_opening}
---

请进行你的开篇立论：
1. 明确你的核心立场
2. 逐一反驳正方的论据
3. 给出你的 3-5 个核心论据
4. 结构清晰"""
    con_opening = await call_ai(con, [{"role": "user", "content": con_prompt}])
    con_rounds.append(con_opening)

    # ---------- 后续轮次 ----------
    for r in range(2, rounds + 1):
        logger.info(f"=== Round {r}: 自由攻防 ===")

        # 正方回应反方上一轮
        pro_prompt = f"""第 {r} 轮辩论。反方（{con_label}）上一轮说：

---
{con_rounds[-1]}
---

你作为正方（{pro_label}），请回应：
1. 逐一反驳反方的攻击
2. 强化你的核心论点
3. 指出反方逻辑中的漏洞
4. 如有必要，修正或限定你的立场"""
        pro_resp = await call_ai(pro, [{"role": "user", "content": pro_prompt}])
        pro_rounds.append(pro_resp)

        # 反方回应正方这一轮
        con_prompt = f"""第 {r} 轮辩论。正方（{pro_label}）刚才说：

---
{pro_rounds[-1]}
---

你作为反方（{con_label}），请回应：
1. 继续攻击正方的薄弱点
2. 强化你的反对论据
3. 指出正方逻辑中的漏洞
4. 如有必要，修正或限定你的立场"""
        con_resp = await call_ai(con, [{"role": "user", "content": con_prompt}])
        con_rounds.append(con_resp)

    # ---------- 裁判评判 ----------
    logger.info("=== 裁判评判 ===")

    # 选择未参与辩论的 AI 做裁判，优先 deepseek
    judge: str
    if "deepseek" not in [pro, con]:
        judge = "deepseek"
    elif "kimi" not in [pro, con]:
        judge = "kimi"
    elif "qwen" not in [pro, con]:
        judge = "qwen"
    else:
        judge = "glm-5"
    _, _, judge_label = get_client(judge)

    # 构建辩论记录
    debate_log_parts = [f"## 正方（{pro_label} / {pro}）\n"]
    for i, r_text in enumerate(pro_rounds, 1):
        debate_log_parts.append(f"### 正方第 {i} 轮\n{r_text}\n")
    debate_log_parts.append(f"\n## 反方（{con_label} / {con}）\n")
    for i, r_text in enumerate(con_rounds, 1):
        debate_log_parts.append(f"### 反方第 {i} 轮\n{r_text}\n")
    debate_log = "\n".join(debate_log_parts)

    judge_prompt = f"""你作为辩论裁判（{judge_label}），请客观评判以下辩论。

辩题：{topic}

{debate_log}

请按以下结构给出评判：

1. **双方论点总结**：各方核心观点（各不超过 5 条）

2. **📊 结构化评分**（每项 1-10 分，10 分最优）：

| 评分维度 | 正方（{pro_label}） | 反方（{con_label}） |
|----------|---------------------|---------------------|
| 逻辑严密性 | ? | ? |
| 论据充分性 | ? | ? |
| 反驳力度 | ? | ? |
| 说服力 | ? | ? |

3. **分项点评**：
   - 逻辑严密性：双方论证链的完整性和漏洞
   - 论据充分性：论据的质量、相关性和说服力
   - 反驳力度：在攻防转换中的表现
   - 说服力：综合印象

4. **胜负判定**：🏆 正方胜 / 反方胜 / 平局，并说明核心理由

5. **最终建议**：抛开辩论立场，综合双方有价值观点，给出实际可操作的建议"""

    judgement = await call_ai(judge, [{"role": "user", "content": judge_prompt}])

    result = f"""# ⚔️ AI 辩论报告

**辩题：** {topic}
**正方：** {pro_label}（{pro}）
**反方：** {con_label}（{con}）
**轮数：** {rounds} 轮
**裁判：** {judge_label}（{judge}）

---

{debate_log}

---

## 🏛️ 裁判点评（{judge_label}）

{judgement}
"""

    # 持久化保存
    if save_to:
        try:
            save_path = os.path.expanduser(save_to)
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(result)
            result += f"\n\n> 💾 辩论记录已保存到: {save_path}"
            logger.info(f"Debate saved to {save_path}")
        except Exception as e:
            result += f"\n\n> ⚠️ 保存失败: {e}"

    return result


# ============================================================
# Tool 10: health_check — 健康检查
# ============================================================
@mcp.tool()
async def health_check() -> str:
    """
    检查所有 AI 的 API Key 配置和网络连通性。

    Returns:
        每个 AI 的健康状态报告（配置状态 + 连通性测试）

    Examples:
        - "检查所有 AI 是否可用"
        - "health_check"
    """
    from datetime import datetime

    all_ais = list(CONFIG.keys()) + ["glm-5"]
    results: list[str] = []

    async def check_one(ai_name: str) -> str:
        # 检查 API Key
        if ai_name == "glm-5":
            api_key = os.getenv("QWEN_API_KEY", "")
            key_name = "QWEN_API_KEY"
        else:
            api_key = CONFIG[ai_name]["api_key"]
            key_name = f"{ai_name.upper()}_API_KEY"

        if not api_key:
            return f"❌ **{ai_name}** — API Key 未配置（`{key_name}` 为空）"

        # 测试连通性
        _, _, label = get_client(ai_name)
        try:
            client, model, _ = get_client(ai_name)

            # 根据 AI 选择 temperature（kimi-k2.6 只允许 temperature=1，不能设为 0）
            if ai_name == "kimi":
                ping_temperature = 1.0
            else:
                ping_temperature = 0

            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=10,
                temperature=ping_temperature,
            )
            pong = (resp.choices[0].message.content or "").strip()
            return f"✅ **{ai_name}**（{label}）— 正常（model=`{model}`，pong=`{pong[:30]}`）"
        except Exception as e:
            err_msg = str(e)[:200]
            return f"⚠️ **{ai_name}**（{label}）— 连接失败: {err_msg}"

    results = await asyncio.gather(*[check_one(name) for name in all_ais])

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ok_count = sum(1 for r in results if r.startswith("✅"))
    total = len(results)

    return (
        f"# 🏥 AI 团队健康检查\n\n"
        f"**检查时间：** {timestamp}\n"
        f"**状态：** {ok_count}/{total} 正常\n\n"
        + "\n\n".join(results)
    )


# ============================================================
# Tool 11: check_balance — 查询 API 余额 💰
# ============================================================
@mcp.tool()
async def check_balance() -> str:
    """
    检查所有已配置 AI 的 API 剩余额度/余额。

    支持的查询方式：
    - DeepSeek：GET /user/balance（返回 CNY 余额）
    - Kimi/Moonshot：GET /v1/users/me/balance
    - StepFun：GET /v1/accounts（返回现金 + 赠送金）
    - Qwen/GLM-5（DashScope）：无公开 API，需登录控制台查看

    Returns:
        每个 AI 的余额报告

    Examples:
        - "查一下各 AI 还剩多少余额"
        - "check_balance"
    """
    from datetime import datetime

    async def _get(url: str, api_key: str, timeout: float = 10.0) -> dict | str:
        """发送 GET 请求，返回 JSON 或错误文本。"""
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(url, headers={"Authorization": f"Bearer {api_key}"})
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except Exception:
                        return resp.text[:500]
                else:
                    return f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as e:
            return f"请求失败: {e}"

    results: list[str] = []

    # ═══ DeepSeek ═══
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "")
    if deepseek_key:
        data = await _get("https://api.deepseek.com/user/balance", deepseek_key)
        if isinstance(data, dict) and data.get("is_available") is not None:
            av = "✅ 可用" if data["is_available"] else "❌ 不可用"
            lines = [f"### 🔵 DeepSeek"]
            lines.append(f"**状态：** {av}")
            for bi in data.get("balance_infos", []):
                currency = bi.get("currency", "?")
                total = bi.get("total_balance", "?")
                granted = bi.get("granted_balance", "?")
                topped_up = bi.get("topped_up_balance", "?")
                lines.append(f"- 💰 总余额：**{total} {currency}**")
                lines.append(f"  - 充值余额：{topped_up} {currency}")
                lines.append(f"  - 赠送余额：{granted} {currency}")
            results.append("\n".join(lines))
        else:
            results.append(f"### 🔵 DeepSeek\n⚠️ 查询异常: {data}")
    else:
        results.append("### 🔵 DeepSeek\n⚪ 未配置 API Key")

    # ═══ Kimi / Moonshot ═══
    moonshot_key = os.getenv("MOONSHOT_API_KEY", "")
    if moonshot_key:
        data = await _get("https://api.moonshot.cn/v1/users/me/balance", moonshot_key)
        if isinstance(data, dict):
            # Moonshot 返回格式: {"data": {"total_balance": ..., "available_balance": ..., ...}}
            d = data.get("data", data)
            total = d.get("total_balance", "?")
            available = d.get("available_balance", total)
            voucher = d.get("voucher_balance", "?")
            cash = d.get("cash_balance", "?")
            lines = [f"### 🟣 Kimi / Moonshot"]
            lines.append(f"- 💰 总余额：**{total}**")
            if available != total:
                lines.append(f"- ✅ 可用余额：**{available}**")
            lines.append(f"  - 现金余额：{cash}")
            lines.append(f"  - 赠送余额：{voucher}")
            results.append("\n".join(lines))
        else:
            results.append(f"### 🟣 Kimi / Moonshot\n⚠️ 查询异常: {data}")
    else:
        results.append("### 🟣 Kimi / Moonshot\n⚪ 未配置 API Key")

    # ═══ StepFun ═══
    stepfun_key = os.getenv("STEPFUN_API_KEY", "")
    if stepfun_key:
        data = await _get("https://api.stepfun.com/v1/accounts", stepfun_key)
        if isinstance(data, dict) and "balance" in data:
            balance = data.get("balance", "?")
            cash = data.get("total_cash_balance", "?")
            voucher = data.get("total_voucher_balance", "?")
            acct_type = data.get("type", "?")
            lines = [f"### 🟠 StepFun"]
            lines.append(f"- 账户类型：{acct_type}")
            lines.append(f"- 💰 可用余额：**{balance}**")
            lines.append(f"  - 现金余额：{cash}")
            lines.append(f"  - 赠送余额：{voucher}")
            results.append("\n".join(lines))
        else:
            results.append(f"### 🟠 StepFun\n⚠️ 查询异常: {data}")
    else:
        results.append("### 🟠 StepFun\n⚪ 未配置 API Key")

    # ═══ Qwen / GLM-5 (DashScope) ═══
    qwen_key = os.getenv("QWEN_API_KEY", "")
    if qwen_key:
        results.append(
            "### 🔴 Qwen / GLM-5（DashScope）\n"
            "⚠️ DashScope **无公开余额查询 API**，请登录控制台查看：\n"
            "👉 https://dashscope.console.aliyun.com/overview"
        )
    else:
        results.append("### 🔴 Qwen / GLM-5（DashScope）\n⚪ 未配置 API Key")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"# 💰 AI API 余额查询\n\n"
        f"**查询时间：** {timestamp}\n\n"
        + "\n\n".join(results)
        + "\n\n---\n> 💡 提示：余额为 0 或接近 0 时请及时充值，避免影响正常使用。"
    )


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    mcp.run()

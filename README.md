# LangGraph DeepAgent —— 模型自反思 Agent

基于 [LangGraph](https://github.com/langchain-ai/langgraph) 实现的自反思（Self-Reflection）Agent，通过迭代生成-评估-修订循环来持续提升输出质量。

## 项目结构

```
langgraph_deepAgent/
├── src/
│   ├── __init__.py      # 包入口
│   ├── state.py         # Agent 状态定义
│   ├── nodes.py         # 生成节点 & 反思节点
│   └── graph.py         # LangGraph 计算图构建
├── main.py              # 运行入口
├── requirements.txt     # 项目依赖
└── .env.example         # 环境变量模板
```

## 快速开始

### 1. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填写 OPENAI_API_KEY
```

### 2. 激活虚拟环境

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. 运行 Demo

```bash
python main.py
```

## 工作原理

```
任务输入
   │
   ▼
┌─────────┐     ┌──────────┐
│  生成节点 │────▶│  反思节点  │
│ generate│◀────│  reflect │
└─────────┘     └──────────┘
                     │
              [PASS] │ [REVISE]
                     │
                 ┌───┴───┐
               END     继续迭代
```

1. **生成（Generate）**：LLM 根据任务生成草稿，若有反思建议则一并参考。
2. **反思（Reflect）**：评估模型从完整性、准确性、清晰度、深度四个维度打分；平均 ≥ 8 分输出 `[PASS]`，否则输出 `[REVISE]`。
3. **路由**：通过 → 结束；未通过且未超出最大迭代次数 → 返回生成节点修订。

## 环境变量

| 变量 | 说明 | 默认值 |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI API Key（必填） | — |
| `OPENAI_BASE_URL` | API 接口地址 | `https://api.openai.com/v1` |
| `MODEL_NAME` | 使用的模型 | `gpt-4o-mini` |
| `MAX_ITERATIONS` | 最大反思迭代次数 | `3` |
尝试langgraph的新功能

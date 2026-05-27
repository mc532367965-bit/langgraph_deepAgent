from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from .state import ReflectionState


# ────────────────────────── 生成节点 ──────────────────────────

GENERATE_SYSTEM_PROMPT = """你是一位专业的内容创作助手。
根据用户的任务生成高质量的回答。
如果有来自评估者的改进建议，请认真参考并优化你的回答。"""


def generate_node(state: ReflectionState, llm: BaseChatModel) -> dict:
    """生成/修订草稿"""
    iteration = state.get("iteration", 0)
    critique = state.get("critique", "")

    if iteration == 0 or not critique:
        user_content = f"请完成以下任务，给出详细、专业的回答：\n\n{state['task']}"
    else:
        user_content = (
            f"任务：{state['task']}\n\n"
            f"你当前的回答：\n{state['draft']}\n\n"
            f"评估者的改进建议：\n{critique}\n\n"
            "请根据上述建议，对你的回答进行改进和优化："
        )

    messages = [
        SystemMessage(content=GENERATE_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)

    return {
        "draft": response.content,
        "iteration": iteration + 1,
        "history": [
            {
                "round": iteration + 1,
                "stage": "generate",
                "content": response.content,
            }
        ],
    }


# ────────────────────────── 反思节点 ──────────────────────────

REFLECT_SYSTEM_PROMPT = """你是一位严格但公正的内容评估专家。
你的职责是对给定任务的回答进行多维度评估，并提出具体的改进建议。
评估维度：
1. 完整性（1-10）：是否完整回答了任务的所有要求？
2. 准确性（1-10）：内容是否准确，有无错误？
3. 清晰度（1-10）：表达是否清晰流畅，易于理解？
4. 深度（1-10）：分析是否深入，是否有独到见解？

评估规则：
- 当四项平均分 >= 8 时，在回复末尾输出：[PASS]
- 否则，给出具体改进建议，并在末尾输出：[REVISE]
"""


def reflect_node(state: ReflectionState, llm: BaseChatModel) -> dict:
    """评估草稿质量并给出改进建议"""
    user_content = (
        f"原始任务：{state['task']}\n\n"
        f"待评估的回答：\n{state['draft']}"
    )

    messages = [
        SystemMessage(content=REFLECT_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]
    response = llm.invoke(messages)
    critique = response.content
    is_done = "[PASS]" in critique

    return {
        "critique": critique,
        "is_done": is_done,
        "history": [
            {
                "round": state["iteration"],
                "stage": "reflect",
                "content": critique,
                "passed": is_done,
            }
        ],
    }


# ────────────────────────── 路由函数 ──────────────────────────

def should_continue(state: ReflectionState) -> str:
    """决定下一步：继续迭代还是结束"""
    if state.get("is_done", False):
        return "end"
    if state.get("iteration", 0) >= state.get("max_iterations", 3):
        return "end"
    return "revise"

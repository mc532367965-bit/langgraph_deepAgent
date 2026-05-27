import functools
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .nodes import generate_node, reflect_node, should_continue
from .state import ReflectionState

load_dotenv()


def build_reflection_graph() -> StateGraph:
    """构建自反思 Agent 的计算图"""
    model_name = os.getenv("MODEL_NAME", "deepseek-chat")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0.7,
    )

    # 将 llm 注入节点函数（偏函数绑定）
    _generate = functools.partial(generate_node, llm=llm)
    _reflect = functools.partial(reflect_node, llm=llm)

    # 构建图
    graph = StateGraph(ReflectionState)

    graph.add_node("generate", _generate)
    graph.add_node("reflect", _reflect)

    # 设置入口节点
    graph.set_entry_point("generate")

    # generate -> reflect（始终流向反思节点）
    graph.add_edge("generate", "reflect")

    # reflect -> 条件路由（通过则结束，否则继续修订）
    graph.add_conditional_edges(
        "reflect",
        should_continue,
        {
            "revise": "generate",
            "end": END,
        },
    )

    return graph.compile()

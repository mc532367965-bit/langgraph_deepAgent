"""
LangGraph DeepAgent —— 模型自反思 Demo
运行前请先复制 .env.example 为 .env 并填写 OPENAI_API_KEY
"""

import os

from dotenv import load_dotenv

from src import build_reflection_graph

load_dotenv()


def run_agent(task: str, max_iterations: int = 3) -> dict:
    """
    运行自反思 Agent

    Args:
        task: 需要完成的任务描述
        max_iterations: 最大反思迭代次数

    Returns:
        最终状态字典，包含最终回答、历史记录等
    """
    graph = build_reflection_graph()

    initial_state = {
        "task": task,
        "draft": "",
        "critique": "",
        "iteration": 0,
        "max_iterations": max_iterations,
        "is_done": False,
        "history": [],
    }

    print(f"\n{'='*60}")
    print(f"任务：{task}")
    print(f"最大迭代次数：{max_iterations}")
    print(f"{'='*60}\n")

    final_state = graph.invoke(initial_state)

    # 打印迭代过程
    for record in final_state["history"]:
        stage = record["stage"]
        round_num = record["round"]

        if stage == "generate":
            print(f"【第 {round_num} 轮 · 生成】")
            print(record["content"])
            print()
        elif stage == "reflect":
            passed = record.get("passed", False)
            status = "✅ 通过" if passed else "🔄 需改进"
            print(f"【第 {round_num} 轮 · 反思】{status}")
            print(record["content"])
            print()

    print(f"{'='*60}")
    total_rounds = final_state["iteration"]
    passed = final_state.get("is_done", False)
    print(f"完成！共迭代 {total_rounds} 轮，最终{'通过评估' if passed else '达到最大迭代次数'}。")
    print(f"{'='*60}\n")

    return final_state


if __name__ == "__main__":
    # 示例任务
    task = (
        "请解释什么是大型语言模型（LLM）的'涌现能力'（Emergent Abilities），"
        "并举出具体例子说明其重要性。"
    )

    result = run_agent(task, max_iterations=3)

    print("\n最终回答：")
    print(result["draft"])

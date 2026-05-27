from typing import TypedDict, List, Annotated
import operator


class ReflectionState(TypedDict):
    """自反思 Agent 的状态定义"""
    task: str                                          # 原始任务
    draft: str                                         # 当前生成的草稿
    critique: str                                      # 反思/批判内容
    iteration: int                                     # 当前迭代轮次
    max_iterations: int                                # 最大迭代轮次
    is_done: bool                                      # 是否通过评估
    history: Annotated[List[dict], operator.add]       # 历史迭代记录

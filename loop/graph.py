"""LangGraph 对话循环。

START → agent → tools → agent → … → END

agent 每次调用模型前，都用 project() 生成【当前记忆】放进系统提示。
模型只能通过记忆工具读写，不能直接改数据库。memory_consolidate 会把未提炼的经历蒸馏成状态。
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from canon.mode import FULL, CanonMode
from canon.project import project_memory
from canon.store import Store
from loop.prompts import system_prompt
from loop.tools import make_tools


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_agent(model, store: Store, *, extractor=None, embedder=None, mode: CanonMode | None = None):
    mode = mode or FULL
    tools = make_tools(store, extractor=extractor, embedder=embedder, mode=mode)
    bound = model.bind_tools(tools)

    def agent(state: AgentState):
        projection_prompt = system_prompt(project_memory(store, mode=mode), mode)
        dialog = [message for message in state["messages"] if not isinstance(message, SystemMessage)]
        reply = bound.invoke([SystemMessage(content=projection_prompt), *dialog])
        return {"messages": [reply]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_conversation(
    app,
    turns: list[str],
    *,
    state: dict | None = None,
    recursion_limit: int = 8,
) -> tuple[dict, list[str]]:
    current = {"messages": list(state["messages"])} if state else {"messages": []}
    replies: list[str] = []
    for text in turns:
        history = list(current["messages"])
        history.append(HumanMessage(content=text))
        current = app.invoke({"messages": history}, config={"recursion_limit": recursion_limit})
        replies.append(message_text(current["messages"][-1]))
    return current, replies


def message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


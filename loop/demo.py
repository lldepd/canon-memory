"""离线假模型。

它只模拟「宿主模型决定调用哪个工具、填什么参数」。
一条记忆算新增、改口还是重复，仍然只由 canon.writer 决定。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

DEMO_TURNS = [
    "我住在上海",
    "我搬到杭州了",
    "我住哪？",
    "上周因为通勤两小时太累，才从上海搬过来",
]


class DemoModel:
    def __init__(self) -> None:
        self._call_id = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"好，记忆已经更新。{last.content}")

        text = _latest_human(messages)
        if _asks_residence(text):
            return AIMessage(content=_residence_answer(_system_text(messages)))
        if _is_note(text):
            return self._tool_call("note", text, "", text)
        city = _city(text)
        if city:
            return self._tool_call("fact", city, "residence", text)
        return AIMessage(content="直接告诉我要记住的状态或经历就行。")

    def _tool_call(self, kind: str, value: str, attribute: str, origin_text: str) -> AIMessage:
        self._call_id += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "memory_add",
                    "args": {
                        "kind": kind,
                        "value": value,
                        "attribute": attribute,
                        "origin_text": origin_text,
                    },
                    "id": f"call_{self._call_id}",
                }
            ],
        )


def _latest_human(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content
    return ""


def _system_text(messages) -> str:
    for message in messages:
        if isinstance(message, SystemMessage) and isinstance(message.content, str):
            return message.content
    return ""


def _asks_residence(text: str) -> bool:
    return any(phrase in text for phrase in ("住哪", "住在哪", "住在哪里", "住哪儿"))


def _is_note(text: str) -> bool:
    return any(word in text for word in ("因为", "通勤", "经历"))


def _city(text: str) -> str | None:
    cities = ("杭州", "上海", "北京", "深圳")
    for marker in ("搬到", "住在", "定居"):
        index = text.find(marker)
        if index < 0:
            continue
        tail = text[index:]
        for city in cities:
            if city in tail:
                return city
    if any(word in text for word in ("住", "搬")):
        for city in cities:
            if city in text:
                return city
    return None


def _residence_answer(system: str) -> str:
    prefix = "- residence："
    for line in system.splitlines():
        if line.startswith(prefix):
            value = line[len(prefix):].split("（id=", 1)[0].strip()
            return f"你现在住在{value}。"
    return "我还不知道你住在哪里。"

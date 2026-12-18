"""用聊天模型把一条经历抽成若干当前状态。失败时抛 ValueError，不写库。"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from canon.consolidate import FactDraft, parse_fact_drafts
from canon.models import MemoryRecord

_SYSTEM = """你是记忆蒸馏器。根据一条已经记下的经历，抽出仍成立的当前状态。只输出 JSON，不要解释。

每条状态是一个对象：
- attribute：英文小写蛇形，如 residence、diet_restriction、wake_time
- applies_when：条件或子项，如 morning、酒类；没有就用空字符串
- value：短结论，不要把整段经历抄进去

规则：
- 只抽会改口的当前状态。原因、经过、情绪留在经历里，不要写成 fact。
- 同一类状态要能并存时，用不同的 applies_when，不要挤进一个 value。
- 经历里没有稳定状态时，返回 {"facts":[]}。
- 不要发明经历里没说过的内容。

输出格式：
{"facts":[{"attribute":"diet_restriction","applies_when":"酒类","value":"戒酒"}]}
"""


class LlmFactExtractor:
    def __init__(self, model) -> None:
        self._model = model

    def __call__(self, note: MemoryRecord, facts: list[MemoryRecord]) -> list[FactDraft]:
        reply = self._model.invoke(
            [
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=_user_prompt(note, facts)),
            ]
        )
        return parse_fact_drafts(_message_text(reply))


def _user_prompt(note: MemoryRecord, facts: list[MemoryRecord]) -> str:
    lines = [f"经历 id：{note.id}", f"经历：{note.value}"]
    if note.origin_text and note.origin_text != note.value:
        lines.append(f"用户原话：{note.origin_text}")
    if facts:
        lines.append("当前已有状态（供对照，未改口的不必重复）：")
        for fact in facts:
            label = fact.attribute
            if fact.applies_when:
                label = f"{label}（{fact.applies_when}）"
            lines.append(f"- {label}：{fact.value}")
    else:
        lines.append("当前还没有状态。")
    return "\n".join(lines)


def _message_text(message) -> str:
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

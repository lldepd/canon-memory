"""开发阶段：把 LangGraph 对话 state 落到本地文件，方便关终端后继续测。

- dev_session.json：完整 messages，启动时自动恢复
- dev_session.md：同目录下自动生成，只给人看，不要手改
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)

SESSION_VERSION = 1


def default_session_json(root: Path) -> Path:
    return root / "data" / "dev_session.json"


def markdown_path(json_path: Path) -> Path:
    return json_path.with_suffix(".md")


def load_session(path: Path) -> list[BaseMessage]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("version") != SESSION_VERSION:
        raise ValueError(f"不支持的会话文件版本：{raw.get('version')}")
    return messages_from_dict(raw.get("messages", []))


def save_session(path: Path, messages: list[BaseMessage], *, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": SESSION_VERSION,
        "updated_at": _now(),
        "message_count": len(messages),
        "note": note,
        "messages": messages_to_dict(_storable_messages(messages)),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path(path).write_text(_render_markdown(payload), encoding="utf-8")


def clear_session(path: Path) -> None:
    for candidate in (path, markdown_path(path)):
        if candidate.is_file():
            candidate.unlink()


def _storable_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    # System 每轮由 agent 现算，不必落盘；避免文件膨胀和过期记忆投影。
    from langchain_core.messages import SystemMessage

    return [message for message in messages if not isinstance(message, SystemMessage)]


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# 开发会话摘要",
        "",
        f"- 版本：`{payload.get('version')}`",
        f"- 更新时间：`{payload.get('updated_at')}`",
        f"- 消息条数：`{payload.get('message_count')}`",
    ]
    if payload.get("note"):
        lines.append(f"- 备注：{payload['note']}")
    lines.extend(["", "恢复对话请用同目录的 `dev_session.json`（本文件仅阅读）。", "", "---", ""])

    for index, item in enumerate(payload.get("messages", []), start=1):
        role = item.get("type", "?")
        data = item.get("data") or {}
        content = _stringify_content(data.get("content"))
        lines.append(f"## {index}. {role}")
        if content:
            lines.append("")
            lines.append(content)
        tool_calls = data.get("tool_calls") or []
        if tool_calls:
            lines.append("")
            lines.append("**工具调用**")
            for call in tool_calls:
                name = call.get("name", "?")
                args = call.get("args", {})
                lines.append(f"- `{name}` → `{json.dumps(args, ensure_ascii=False)}`")
        if role == "tool":
            tool_call_id = data.get("tool_call_id")
            if tool_call_id:
                lines.append("")
                lines.append(f"_tool_call_id: {tool_call_id}_")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts).strip()
    return str(content).strip()


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

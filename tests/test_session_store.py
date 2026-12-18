"""开发会话文件的读写与 Markdown 摘要。"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from loop.session_store import (
    clear_session,
    load_session,
    markdown_path,
    save_session,
)


def test_roundtrip_messages(tmp_path):
    json_path = tmp_path / "dev_session.json"
    messages = [
        HumanMessage(content="我住在上海"),
        AIMessage(content="", tool_calls=[{"name": "memory_add", "args": {"kind": "fact"}, "id": "c1"}]),
        ToolMessage(content="已记下", tool_call_id="c1"),
        AIMessage(content="好的，记下了。"),
    ]
    save_session(json_path, messages)
    loaded = load_session(json_path)
    assert len(loaded) == 4
    assert isinstance(loaded[0], HumanMessage)
    assert loaded[0].content == "我住在上海"
    assert markdown_path(json_path).is_file()
    md = markdown_path(json_path).read_text(encoding="utf-8")
    assert "我住在上海" in md
    assert "memory_add" in md


def test_clear_session(tmp_path):
    json_path = tmp_path / "dev_session.json"
    save_session(json_path, [HumanMessage(content="hi")])
    clear_session(json_path)
    assert not json_path.is_file()
    assert not markdown_path(json_path).is_file()

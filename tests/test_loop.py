"""LangGraph 循环会把工具调用交给记忆模块，并在下一轮只看到仍生效的事实。"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from canon.project import project_memory
from canon.store import Store
from loop.demo import DEMO_TURNS, DemoModel
from loop.graph import build_agent, run_conversation


class ScriptedModel:
    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.calls: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("脚本里的模型回复已经用完")
        return self.replies.pop(0)


def test_graph_has_agent_and_tools(tmp_path):
    store = Store(tmp_path / "memory.db")
    app = build_agent(ScriptedModel([]), store)
    names = set(app.get_graph().nodes)
    assert "agent" in names
    assert "tools" in names
    store.close()


def test_scripted_tool_call_writes_fact(tmp_path):
    store = Store(tmp_path / "memory.db")
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "memory_add",
                        "args": {"kind": "fact", "attribute": "residence", "value": "杭州"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="记下了，你住在杭州。"),
        ]
    )
    app = build_agent(model, store)
    state, replies = run_conversation(app, ["我搬到杭州了"])

    assert replies == ["记下了，你住在杭州。"]
    assert "- residence：杭州" in project_memory(store)
    assert all(not isinstance(message, SystemMessage) for message in state["messages"])
    assert "杭州" in model.calls[1][0].content
    store.close()


def test_demo_revise_then_answer_from_projection(tmp_path):
    store = Store(tmp_path / "memory.db")
    app = build_agent(DemoModel(), store)
    _state, replies = run_conversation(app, DEMO_TURNS)

    assert "上海" in replies[0]
    assert "杭州" in replies[1]
    assert replies[2] == "你现在住在杭州。"
    assert "通勤" in replies[3]

    text = project_memory(store)
    assert "- residence：杭州" in text
    assert "- residence：上海" not in text
    assert "通勤两小时太累" in text

    rows = {record.value: record for record in store.all_records()}
    assert rows["上海"].status == "superseded"
    assert rows["杭州"].status == "active"
    assert rows["杭州"].supersede_of == rows["上海"].id
    assert sum(record.kind == "note" for record in store.all_records()) == 1
    store.close()


def test_second_turn_sees_memory_without_storing_system_message(tmp_path):
    store = Store(tmp_path / "memory.db")
    model = ScriptedModel([AIMessage(content="你住在杭州。")])
    app = build_agent(model, store)
    from canon.writer import write_memory

    write_memory(store, kind="fact", attribute="residence", value="杭州")
    run_conversation(app, ["我住哪？"])

    seen = model.calls[0]
    assert isinstance(seen[0], SystemMessage)
    assert "杭州" in seen[0].content
    assert isinstance(seen[1], HumanMessage)
    store.close()

"""memory_search 关键词检索。"""

from canon.search import search_memory
from canon.store import Store
from canon.writer import write_memory


def test_search_finds_note_and_fact(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="fact", attribute="residence", value="杭州")
    write_memory(store, kind="note", value="因为上海通勤两小时太累才搬家")
    write_memory(store, kind="note", value="医生让少盐")

    text = search_memory(store, "通勤 上海")
    assert "太累才搬家" in text
    assert "residence" not in text

    text2 = search_memory(store, "杭州")
    assert "residence" in text2
    assert "杭州" in text2
    store.close()


def test_search_include_history_finds_superseded(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="fact", attribute="residence", value="上海", observed_at="2026-01-01T00:00:00+00:00")
    write_memory(store, kind="fact", attribute="residence", value="杭州", observed_at="2026-06-01T00:00:00+00:00")

    active_only = search_memory(store, "上海", include_history=False)
    assert "未找到" in active_only or "上海" not in active_only

    with_history = search_memory(store, "上海", include_history=True)
    assert "上海" in with_history
    assert "已退役" in with_history
    store.close()


def test_search_empty_query(tmp_path):
    store = Store(tmp_path / "memory.db")
    assert "不能为空" in search_memory(store, "   ")
    store.close()

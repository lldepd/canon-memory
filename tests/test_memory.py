"""记忆模块：新增、改口、重复、经历追加。"""

import pytest

from canon.project import project_memory
from canon.search import search_memory
from canon.store import Store
from canon.writer import write_memory


def test_fact_then_revise_keeps_old_row(tmp_path):
    store = Store(tmp_path / "memory.db")
    first = write_memory(store, kind="fact", attribute="residence", value="上海", observed_at="2026-01-01T00:00:00+00:00")
    second = write_memory(store, kind="fact", attribute="residence", value="杭州", observed_at="2026-06-01T00:00:00+00:00")

    assert first.op == "add"
    assert second.op == "revise"
    assert second.retired_id == first.record.id
    assert second.record.supersede_of == first.record.id

    rows = {record.value: record for record in store.all_records()}
    assert rows["上海"].status == "superseded"
    assert rows["杭州"].status == "active"
    assert project_memory(store) == f"【当前事实】\n- residence：杭州（id={second.record.id}）"
    store.close()


def test_same_fact_is_noop(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="fact", attribute="wake_time", value="07:00")
    again = write_memory(store, kind="fact", attribute="wake_time", value=" 07:00 ")

    assert again.op == "noop"
    assert len(store.all_records()) == 1
    store.close()


def test_note_does_not_retire_fact(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="fact", attribute="residence", value="杭州")
    note = write_memory(store, kind="note", value="因为通勤太累才搬家", observed_at="2026-06-02T00:00:00+00:00")
    duplicate = write_memory(store, kind="note", value="因为通勤太累才搬家")

    assert note.op == "add"
    assert duplicate.op == "noop"
    text = project_memory(store)
    assert "- residence：杭州" in text
    assert "- 因为通勤太累才搬家" in text
    assert len(store.all_records()) == 2
    store.close()


def test_different_slots_coexist(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="fact", attribute="drink", value="咖啡", applies_when="morning")
    write_memory(store, kind="fact", attribute="drink", value="牛奶", applies_when="evening")
    write_memory(store, kind="fact", attribute="residence", value="杭州")

    text = project_memory(store)
    assert "- drink（morning）：咖啡" in text
    assert "- drink（evening）：牛奶" in text
    assert "- residence：杭州" in text
    store.close()


def test_fact_points_at_note_only_when_explicit(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="因胃炎做胃镜，医嘱戒酒")
    fact = write_memory(
        store,
        kind="fact",
        attribute="diet_restriction",
        applies_when="酒类",
        value="戒酒",
        derived_from=note.record.id,
    )
    plain = write_memory(store, kind="fact", attribute="residence", value="杭州")

    assert fact.record.derived_from == note.record.id
    assert plain.record.derived_from is None
    text = search_memory(store, "戒酒")
    assert note.record.id in text
    assert "因胃炎做胃镜" in text
    store.close()


def test_derived_from_must_be_an_existing_note(tmp_path):
    store = Store(tmp_path / "memory.db")
    with pytest.raises(ValueError):
        write_memory(store, kind="note", value="一段经历", derived_from="mem_missing")
    with pytest.raises(ValueError):
        write_memory(
            store,
            kind="fact",
            attribute="residence",
            value="杭州",
            derived_from="mem_missing",
        )
    store.close()


def test_revise_does_not_inherit_derived_from(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="因胃炎戒酒")
    write_memory(
        store,
        kind="fact",
        attribute="diet_restriction",
        applies_when="酒类",
        value="戒酒",
        derived_from=note.record.id,
    )
    revised = write_memory(
        store,
        kind="fact",
        attribute="diet_restriction",
        applies_when="酒类",
        value="恢复饮酒",
    )

    assert revised.op == "revise"
    assert revised.record.derived_from is None
    store.close()


def test_rejects_empty_fact(tmp_path):
    store = Store(tmp_path / "memory.db")
    with pytest.raises(ValueError):
        write_memory(store, kind="fact", attribute="residence", value="  ")
    with pytest.raises(ValueError):
        write_memory(store, kind="fact", attribute="", value="杭州")
    store.close()


def test_projection_marks_source_without_pasting_the_episode(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="货车在杭州湾跨海大桥自燃，赔了五万")
    write_memory(
        store,
        kind="fact",
        attribute="shipping_rule",
        value="寄合同一律发顺丰并保价",
        derived_from=note.record.id,
    )

    text = project_memory(store, max_chars=None)
    fact_section = text.split("【最近经历】", 1)[0]
    assert "有未展开的来源经历" in fact_section
    assert "杭州湾" not in fact_section
    assert "五万" not in fact_section
    store.close()


def test_project_and_search_include_origin_text(tmp_path):
    from canon.links import link_memories

    store = Store(tmp_path / "memory.db")
    self_care = write_memory(
        store,
        kind="note",
        value="melanie realized looking after herself helps family",
        origin_text="I'm starting to realize that self-care is really important.",
    )
    write_memory(
        store,
        kind="fact",
        attribute="residence",
        value="杭州",
        origin_text="我搬到杭州了",
    )
    projected = project_memory(store, max_chars=None)
    assert "原话：I'm starting to realize that self-care is really important." in projected
    assert "原话：我搬到杭州了" in projected
    hits = search_memory(store, "self-care")
    assert "原话：I'm starting to realize that self-care is really important." in hits
    linked = write_memory(
        store,
        kind="note",
        value="caroline praised the charity race",
        origin_text="That charity race sounds great, Mel!",
    )
    link_memories(store, linked.record.id, self_care.record.id, "follows")
    linked_hits = search_memory(store, "charity race")
    assert "接着之前的经历" in linked_hits
    assert "原话：I'm starting to realize that self-care is really important." in linked_hits
    store.close()


def test_project_memory_core_slots_first_and_char_budget(tmp_path):
    store = Store(tmp_path / "memory.db")
    # 写入非核心槽位（按字母序原本排在 residence 前面）与核心槽位
    write_memory(store, kind="fact", attribute="book_preference", value="科幻小说与历史传记")
    write_memory(store, kind="fact", attribute="residence", value="深圳南山")
    for idx in range(6):
        write_memory(
            store,
            kind="note",
            value=f"第 {idx} 段比较长的日常经历记录，用来测试薄 Bootstrap 的字符预算裁剪能力",
            observed_at=f"2026-06-0{idx + 1}T00:00:00+00:00",
        )

    # 1. 核心槽位 residence 应排在非核心 book_preference 之前
    unlimited = project_memory(store, note_limit=10, max_chars=None)
    assert unlimited.index("residence：深圳南山") < unlimited.index("book_preference：科幻小说与历史传记")

    # 2. note_limit 超出时提示用 memory_search
    limited_notes = project_memory(store, note_limit=3, max_chars=None)
    assert "其余 3 条记忆未展开" in limited_notes
    assert "memory_search" in limited_notes

    # 3. 严格字符预算下优先保留核心 fact，并附上 memory_search 提示
    tight = project_memory(store, max_chars=140)
    assert len(tight) <= 140
    assert "residence：深圳南山" in tight
    assert "memory_search" in tight
    store.close()


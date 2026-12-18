"""横向关联：follows 连接经历，alongside 连接状态，检索带出一跳邻居。"""

import pytest

from canon.links import link_memories
from canon.search import search_memory
from canon.store import Store
from canon.writer import write_memory


def test_follow_up_note_is_attached_when_either_side_is_found(tmp_path):
    store = Store(tmp_path / "memory.db")
    earlier = write_memory(store, kind="note", value="因为拉肚子做了胃肠镜")
    later = write_memory(store, kind="note", value="复查肠胃已经恢复")
    linked = link_memories(store, later.record.id, earlier.record.id, "follows")

    assert "follows" in linked
    found_later = search_memory(store, "复查")
    assert "复查肠胃已经恢复" in found_later
    assert "接着之前的经历" in found_later
    assert "因为拉肚子做了胃肠镜" in found_later

    found_earlier = search_memory(store, "胃肠镜")
    assert "后续经历" in found_earlier
    assert "复查肠胃已经恢复" in found_earlier
    store.close()


def test_alongside_is_undirected(tmp_path):
    store = Store(tmp_path / "memory.db")
    coffee = write_memory(store, kind="fact", attribute="coffee_intake", value="戒掉咖啡")
    stomach = write_memory(store, kind="fact", attribute="health_status", applies_when="肠胃", value="恢复期")
    link_memories(store, coffee.record.id, stomach.record.id, "alongside")
    again = link_memories(store, stomach.record.id, coffee.record.id, "alongside")

    assert "已存在" in again
    text = search_memory(store, "戒掉咖啡")
    assert "并列状态" in text
    assert "恢复期" in text
    store.close()


def test_link_rejects_wrong_kinds(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="做了胃肠镜")
    fact = write_memory(store, kind="fact", attribute="coffee_intake", value="戒掉咖啡")

    with pytest.raises(ValueError):
        link_memories(store, fact.record.id, note.record.id, "follows")
    with pytest.raises(ValueError):
        link_memories(store, note.record.id, fact.record.id, "alongside")
    with pytest.raises(ValueError):
        link_memories(store, note.record.id, note.record.id, "follows")
    store.close()

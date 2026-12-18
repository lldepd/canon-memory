"""消融开关：架构模式与检索通道。"""

import pytest

from canon.consolidate import FactDraft, consolidate, format_consolidate_report
from canon.links import link_memories
from canon.mode import mode_from_env, resolve_mode
from canon.project import project_memory
from canon.search import search_memory
from canon.store import Store
from canon.writer import write_memory
from loop.prompts import system_prompt
from loop.tools import make_tools


def _axis(index: int, dim: int = 4) -> list[float]:
    values = [0.0] * dim
    values[index] = 1.0
    return values


class MapEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        vectors = []
        for text in texts:
            if text not in self.mapping:
                return None
            vectors.append(self.mapping[text])
        return vectors


def test_no_state_keeps_both_values_as_notes(tmp_path):
    store = Store(tmp_path / "memory.db")
    mode = resolve_mode("no_state")
    write_memory(store, kind="fact", attribute="residence", value="上海", mode=mode)
    write_memory(store, kind="fact", attribute="residence", value="杭州", applies_when="工作日", mode=mode)

    assert store.active_facts() == []
    notes = [record.value for record in store.active_notes(limit=10)]
    assert "residence：上海" in notes
    assert "residence（工作日）：杭州" in notes
    text = project_memory(store, mode=mode)
    assert "【当前事实】" not in text
    assert "杭州" in text
    assert "上海" in search_memory(store, "上海", mode=mode)
    store.close()


def test_no_note_rejects_episodes_and_hides_existing_ones(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="note", value="因为通勤才搬家")
    mode = resolve_mode("no_note")
    with pytest.raises(ValueError, match="不能写经历"):
        write_memory(store, kind="note", value="又一次搬家", mode=mode)
    write_memory(store, kind="fact", attribute="residence", value="杭州", mode=mode)

    assert "杭州" in project_memory(store, mode=mode)
    assert "通勤" not in project_memory(store, mode=mode)
    assert "未找到" in search_memory(store, "通勤", mode=mode)
    store.close()


def test_no_link_drops_provenance_and_hides_existing_edges(tmp_path):
    store = Store(tmp_path / "memory.db")
    earlier = write_memory(store, kind="note", value="因为拉肚子做了胃肠镜")
    later = write_memory(store, kind="note", value="复查肠胃已经恢复")
    link_memories(store, later.record.id, earlier.record.id, "follows")
    traced_fact = write_memory(
        store,
        kind="fact",
        attribute="coffee_intake",
        value="戒掉咖啡",
        derived_from=earlier.record.id,
    )
    dropped = write_memory(
        store,
        kind="fact",
        attribute="tea_intake",
        value="改喝茶",
        derived_from=earlier.record.id,
        mode=resolve_mode("no_link"),
    )

    assert traced_fact.record.derived_from == earlier.record.id
    assert dropped.record.derived_from is None
    assert "不记录关联" in link_memories(store, later.record.id, earlier.record.id, "follows", mode=resolve_mode("no_link"))
    hidden = search_memory(store, "复查", mode=resolve_mode("no_link"))
    assert "复查肠胃已经恢复" in hidden
    assert "接着之前的经历" not in hidden
    traced = search_memory(store, "戒掉咖啡")
    assert "来自经历" in traced
    untraced = search_memory(store, "戒掉咖啡", mode=resolve_mode("no_link"))
    assert "来自经历" not in untraced
    store.close()


def test_disabled_tools_are_removed_and_prompt_matches(tmp_path):
    store = Store(tmp_path / "memory.db")
    no_link = {tool.name for tool in make_tools(store, mode=resolve_mode("no_link"))}
    no_state = {tool.name for tool in make_tools(store, mode=resolve_mode("no_state"))}
    no_note = {tool.name for tool in make_tools(store, mode=resolve_mode("no_note"))}

    assert "memory_link" not in no_link
    assert "memory_consolidate" in no_link
    assert "memory_consolidate" not in no_state
    assert "memory_link" in no_state
    assert "memory_consolidate" not in no_note
    assert "memory_link" in no_note

    assert "不要写 fact" in system_prompt("空", resolve_mode("no_state"))
    assert "不要写经历" in system_prompt("空", resolve_mode("no_note"))
    assert "不要填 derived_from" in system_prompt("空", resolve_mode("no_link"))
    assert "derived_from" in system_prompt("空")
    store.close()


def test_consolidate_respects_mode(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="医嘱戒酒")

    skipped = consolidate(store, lambda note, facts: [FactDraft("diet_restriction", "戒酒", "酒类")], mode=resolve_mode("no_state"))
    assert "不做经历蒸馏" in format_consolidate_report(skipped)
    assert store.active_facts() == []

    report = consolidate(
        store,
        lambda note, facts: [FactDraft("diet_restriction", "戒酒", "酒类")],
        mode=resolve_mode("no_link"),
    )
    assert report.written == 1
    assert report.outcomes[0].writes[0].record.derived_from is None
    assert store.get(note.record.id) is not None
    store.close()


def test_retrieval_presets_split_keyword_value_and_origin(tmp_path):
    store = Store(tmp_path / "memory.db")
    embedder = MapEmbedder(
        {
            "coffee_intake 戒掉咖啡": _axis(0),
            "diet_restriction 少盐": _axis(1),
            "医生说别喝了": _axis(2),
            "residence 珠海": _axis(1),
            "珠海": _axis(0),
            "口味": _axis(2),
        }
    )
    write_memory(store, kind="fact", attribute="coffee_intake", value="戒掉咖啡", embedder=embedder)
    write_memory(store, kind="fact", attribute="residence", value="珠海", embedder=embedder)
    write_memory(
        store,
        kind="fact",
        attribute="diet_restriction",
        value="少盐",
        origin_text="医生说别喝了",
        embedder=embedder,
    )

    by_keyword = search_memory(store, "珠海", embedder=embedder, mode=resolve_mode("full", "lex"))
    assert "residence" in by_keyword
    assert "coffee_intake" not in by_keyword

    by_value = search_memory(store, "珠海", embedder=embedder, mode=resolve_mode("full", "value"))
    assert "coffee_intake" in by_value
    assert "residence" not in by_value

    origin_only = search_memory(store, "口味", embedder=embedder, mode=resolve_mode("full", "value"))
    assert "未找到" in origin_only
    assert "少盐" in search_memory(store, "口味", embedder=embedder, mode=resolve_mode("full", "dual"))
    store.close()


def test_mode_from_env_and_unknown_names(monkeypatch):
    for key in ("CANON_MODE", "CANON_RETRIEVAL", "CANON_W_LEX", "CANON_W_VAL", "CANON_W_ORIG"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CANON_MODE", "no_link")
    monkeypatch.setenv("CANON_W_LEX", "0.2")
    monkeypatch.setenv("CANON_W_VAL", "0.8")
    monkeypatch.setenv("CANON_W_ORIG", "0")
    mode = mode_from_env()
    assert mode.name == "no_link"
    assert mode.retrieval == "custom"
    assert mode.use_origin is False
    assert mode.weights == pytest.approx((0.2, 0.8, 0.0))

    with pytest.raises(ValueError, match="joint"):
        resolve_mode("full", "joint")
    with pytest.raises(ValueError, match="CANON_MODE"):
        resolve_mode("both")
    monkeypatch.delenv("CANON_W_VAL")
    with pytest.raises(ValueError, match="同时设置"):
        mode_from_env()

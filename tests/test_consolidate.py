"""延迟蒸馏：未提炼的经历变成带 derived_from 的状态，并可通过工具触发。"""

import json
import sqlite3

from canon.consolidate import FactDraft, consolidate, parse_fact_drafts
from canon.project import project_memory
from canon.search import search_memory
from canon.store import Store
from canon.writer import write_memory
from loop.tools import make_tools


def _abstain(note, facts):
    if "戒酒" in note.value:
        return [FactDraft("diet_restriction", "戒酒", "酒类")]
    if "恢复饮酒" in note.value:
        return [FactDraft("diet_restriction", "恢复饮酒", "酒类")]
    return []


def test_note_becomes_fact_with_derived_from(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(
        store,
        kind="note",
        value="因胃炎做胃镜，医嘱戒酒",
        origin_text="医生让我戒酒",
        observed_at="2026-10-01T00:00:00+00:00",
    )

    report = consolidate(store, _abstain)

    assert report.written == 1
    outcome = report.outcomes[0]
    assert outcome.writes[0].op == "add"
    fact = outcome.writes[0].record
    assert fact.derived_from == note.record.id
    assert fact.origin_text == "医生让我戒酒"
    assert fact.observed_at == "2026-10-01T00:00:00+00:00"
    assert "戒酒" in project_memory(store)
    text = search_memory(store, "戒酒")
    assert "因胃炎做胃镜" in text

    again = consolidate(store, _abstain)
    assert again.outcomes == []
    store.close()


def test_later_note_revises_when_distilled_in_time_order(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="note", value="医嘱戒酒", observed_at="2026-10-01T00:00:00+00:00")
    later = write_memory(store, kind="note", value="胃好了，恢复饮酒", observed_at="2026-11-01T00:00:00+00:00")

    consolidate(store, _abstain)

    current = store.active_fact("user", "diet_restriction", "酒类")
    assert current is not None
    assert current.value == "恢复饮酒"
    assert current.derived_from == later.record.id
    store.close()


def test_existing_fact_gains_source_instead_of_a_duplicate(tmp_path):
    store = Store(tmp_path / "memory.db")
    fact = write_memory(store, kind="fact", attribute="diet_restriction", applies_when="酒类", value="戒酒")
    note = write_memory(store, kind="note", value="医嘱戒酒")

    report = consolidate(store, _abstain)

    assert report.outcomes[0].writes[0].op == "noop"
    assert fact.record.id in report.outcomes[0].linked_existing
    assert store.get(fact.record.id).derived_from == note.record.id
    assert len(store.all_records()) == 2
    store.close()


def test_note_without_state_is_not_scanned_again(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="note", value="今天心情不错")
    calls = []

    def extractor(note, facts):
        calls.append(note.id)
        return []

    first = consolidate(store, extractor)
    second = consolidate(store, extractor)

    assert first.outcomes[0].empty
    assert second.outcomes == []
    assert len(calls) == 1
    store.close()


def test_manual_fact_is_not_distilled_again(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="医嘱戒酒")
    write_memory(
        store,
        kind="fact",
        attribute="diet_restriction",
        applies_when="酒类",
        value="戒酒",
        derived_from=note.record.id,
    )

    def explode(note, facts):
        raise AssertionError("已经有来源事实的经历不应再蒸馏")

    report = consolidate(store, explode)
    assert report.outcomes == []
    store.close()


def test_invalid_draft_leaves_the_note_pending(tmp_path):
    store = Store(tmp_path / "memory.db")
    note = write_memory(store, kind="note", value="医嘱戒酒")

    def bad(note, facts):
        return [FactDraft("Diet", "戒酒")]

    report = consolidate(store, bad)
    assert "蛇形" in report.outcomes[0].error
    assert store.undistilled_notes()[0].id == note.record.id
    assert store.active_facts() == []
    store.close()


def test_agent_tool_runs_the_same_channel(tmp_path):
    store = Store(tmp_path / "memory.db")
    write_memory(store, kind="note", value="医嘱戒酒")
    tools = {tool.name: tool for tool in make_tools(store, extractor=_abstain)}

    text = tools["memory_consolidate"].invoke({"limit": 5})

    assert "diet_restriction" in text
    assert "derived_from" in text
    assert store.active_fact("user", "diet_restriction", "酒类") is not None
    missing = {tool.name: tool for tool in make_tools(store)}
    assert "抽取模型" in missing["memory_consolidate"].invoke({"limit": 1})
    store.close()


def test_parse_fact_drafts_accepts_fenced_json():
    raw = """```json
{"facts":[{"attribute":"residence","value":"杭州","applies_when":""}]}
```"""
    drafts = parse_fact_drafts(raw)
    assert drafts == [FactDraft("residence", "杭州", "")]
    assert parse_fact_drafts(json.dumps({"facts": []})) == []


def test_old_database_gains_consolidated_at(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE memory_record (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            subject TEXT NOT NULL,
            attribute TEXT NOT NULL DEFAULT '',
            applies_when TEXT NOT NULL DEFAULT '',
            value TEXT NOT NULL,
            source TEXT NOT NULL,
            origin_text TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            supersede_of TEXT,
            created_at TEXT NOT NULL,
            observed_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    store = Store(path)
    note = write_memory(store, kind="note", value="医嘱戒酒")
    consolidate(store, _abstain)
    assert store.active_facts()[0].derived_from == note.record.id
    store.close()

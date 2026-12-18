"""把尚未提炼的经历蒸馏成当前状态。

对话里可以只快写 note。之后由 consolidate() 扫描这些经历，抽出 fact，
并用 derived_from 指回来源经历。抽不出稳定状态的经历会记一笔，避免下次再扫。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from canon.embed import Embedder
from canon.mode import FULL, CanonMode
from canon.models import MemoryRecord, WriteResult
from canon.store import Store
from canon.writer import format_write_result, write_memory

_ATTRIBUTE = re.compile(r"^[a-z][a-z0-9_]*$")

FactExtractor = Callable[[MemoryRecord, list[MemoryRecord]], list["FactDraft"]]


@dataclass(frozen=True)
class FactDraft:
    attribute: str
    value: str
    applies_when: str = ""


@dataclass(frozen=True)
class NoteOutcome:
    note_id: str
    note_value: str
    writes: tuple[WriteResult, ...] = ()
    linked_existing: tuple[str, ...] = ()
    empty: bool = False
    error: str = ""


@dataclass
class ConsolidateReport:
    outcomes: list[NoteOutcome] = field(default_factory=list)
    skipped: str = ""

    @property
    def written(self) -> int:
        return sum(len(outcome.writes) for outcome in self.outcomes)


def consolidate(
    store: Store,
    extractor: FactExtractor,
    *,
    limit: int = 20,
    embedder: Embedder | None = None,
    mode: CanonMode | None = None,
) -> ConsolidateReport:
    """蒸馏最近若干条尚未提炼的经历。extractor(note, 当前事实) 返回要写入的状态。"""
    mode = mode or FULL
    if not mode.allow_fact or not mode.allow_note:
        return ConsolidateReport(skipped="当前模式不做经历蒸馏。")
    bounded = max(1, min(int(limit), 50))
    report = ConsolidateReport()
    for note in store.undistilled_notes(limit=bounded):
        try:
            drafts = [_validated(draft) for draft in extractor(note, store.active_facts())]
        except (TypeError, ValueError, AttributeError, json.JSONDecodeError) as exc:
            report.outcomes.append(
                NoteOutcome(note_id=note.id, note_value=note.value, error=str(exc))
            )
            continue
        if not drafts:
            store.mark_consolidated(note.id, _now())
            report.outcomes.append(NoteOutcome(note_id=note.id, note_value=note.value, empty=True))
            continue
        writes: list[WriteResult] = []
        linked: list[str] = []
        try:
            for draft in drafts:
                result = write_memory(
                    store,
                    kind="fact",
                    value=draft.value,
                    subject=note.subject,
                    attribute=draft.attribute,
                    applies_when=draft.applies_when,
                    source=note.source,
                    origin_text=note.origin_text or note.value,
                    observed_at=note.observed_at,
                    derived_from=note.id if mode.allow_links else None,
                    embedder=embedder,
                    mode=mode,
                )
                writes.append(result)
                if result.op == "noop" and mode.allow_links and store.attach_derived_from(result.record.id, note.id):
                    linked.append(result.record.id)
        except ValueError as exc:
            report.outcomes.append(
                NoteOutcome(
                    note_id=note.id,
                    note_value=note.value,
                    writes=tuple(writes),
                    linked_existing=tuple(linked),
                    error=str(exc),
                )
            )
            continue
        store.mark_consolidated(note.id, _now())
        report.outcomes.append(
            NoteOutcome(
                note_id=note.id,
                note_value=note.value,
                writes=tuple(writes),
                linked_existing=tuple(linked),
            )
        )
    return report


def parse_fact_drafts(raw: str) -> list[FactDraft]:
    """解析抽取模型返回的 JSON。没有稳定状态时 facts 为空列表。"""
    text = raw.strip()
    if not text:
        raise ValueError("蒸馏结果为空")
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("facts"), list):
        raise ValueError("蒸馏结果必须是 {\"facts\": [...]} ")
    drafts: list[FactDraft] = []
    for item in data["facts"]:
        if not isinstance(item, dict):
            raise ValueError("facts 里的每一项都必须是对象")
        drafts.append(
            FactDraft(
                attribute=str(item.get("attribute") or ""),
                value=str(item.get("value") or ""),
                applies_when=str(item.get("applies_when") or ""),
            )
        )
    return drafts


def format_consolidate_report(report: ConsolidateReport) -> str:
    if report.skipped:
        return report.skipped
    if not report.outcomes:
        return "没有待蒸馏的经历。"
    lines = [f"扫描 {len(report.outcomes)} 条经历，写入 {report.written} 条状态。"]
    for outcome in report.outcomes:
        if outcome.error and not outcome.writes:
            lines.append(f"- {outcome.note_id}：蒸馏失败：{outcome.error}")
            continue
        if outcome.empty:
            lines.append(f"- {outcome.note_id}：没有可沉淀的当前状态（{outcome.note_value}）")
            continue
        for result in outcome.writes:
            extra = ""
            if result.record.id in outcome.linked_existing:
                extra = "，已补上 derived_from"
            lines.append(f"- {outcome.note_id} → {format_write_result(result)}{extra}")
        if outcome.error:
            lines.append(f"- {outcome.note_id}：中途失败：{outcome.error}")
    return "\n".join(lines)


def _validated(draft: FactDraft) -> FactDraft:
    attribute = draft.attribute.strip()
    value = draft.value.strip()
    applies_when = draft.applies_when.strip()
    if not _ATTRIBUTE.fullmatch(attribute):
        raise ValueError(f"attribute 必须是英文小写蛇形：{attribute or '（空）'}")
    if not value:
        raise ValueError(f"{attribute} 的 value 不能为空")
    return FactDraft(attribute=attribute, value=value, applies_when=applies_when)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

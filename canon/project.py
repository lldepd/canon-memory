"""把数据库里仍生效的记录收成一段短文本，给模型看。"""

from __future__ import annotations

from canon.mode import FULL, CanonMode
from canon.models import MemoryRecord
from canon.store import Store

CORE_ATTRIBUTES: tuple[str, ...] = (
    "name",
    "residence",
    "city",
    "occupation",
    "role",
    "wake_time",
    "sleep_time",
    "diet_restriction",
    "allergy",
    "health_status",
)

DEFAULT_MAX_CHARS = 800
DEFAULT_NOTE_LIMIT = 5
_OVERFLOW_HINT = "（其余 {omitted} 条记忆未展开，请按需调用 memory_search 检索。）"


def _format_fact_line(record: MemoryRecord, *, show_source: bool) -> str:
    label = record.attribute
    if record.applies_when:
        label = f"{label}（{record.applies_when}）"
    line = f"- {label}：{record.value}（id={record.id}）"
    origin = _origin_suffix(record)
    if origin:
        line += origin
    elif show_source and record.derived_from:
        line += "（有未展开的来源经历）"
    return line


def _format_note_line(record: MemoryRecord) -> str:
    line = f"- {record.value}（id={record.id}）"
    origin = _origin_suffix(record)
    if origin:
        line += origin
    return line


def _origin_suffix(record: MemoryRecord, *, max_chars: int = 120) -> str:
    origin = (record.origin_text or "").strip()
    if not origin:
        return ""
    if origin.casefold() == (record.value or "").strip().casefold():
        return ""
    if len(origin) > max_chars:
        origin = origin[: max_chars - 1].rstrip() + "…"
    return f"（原话：{origin}）"


def _order_facts_core_first(
    facts: list[MemoryRecord],
    core_attributes: tuple[str, ...],
) -> list[MemoryRecord]:
    core_rank = {attr: idx for idx, attr in enumerate(core_attributes)}
    return sorted(
        facts,
        key=lambda r: (
            0 if r.attribute in core_rank else 1,
            core_rank.get(r.attribute, 0),
            r.attribute,
            r.applies_when,
            r.id,
        ),
    )


def project_memory(
    store: Store,
    *,
    note_limit: int = DEFAULT_NOTE_LIMIT,
    max_chars: int | None = DEFAULT_MAX_CHARS,
    core_attributes: tuple[str, ...] = CORE_ATTRIBUTES,
    mode: CanonMode | None = None,
) -> str:
    mode = mode or FULL
    all_facts = _order_facts_core_first(store.active_facts(), core_attributes) if mode.allow_fact else []
    if mode.allow_note:
        total_notes = store.count_active_notes()
        recent_notes = store.active_notes(limit=note_limit) if note_limit > 0 else []
    else:
        total_notes = 0
        recent_notes = []

    if not all_facts and total_notes == 0:
        return "（还没有记住任何内容。）"

    fact_lines = [_format_fact_line(r, show_source=mode.allow_links) for r in all_facts]
    note_lines = [_format_note_line(r) for r in recent_notes]
    notes_hidden_by_limit = max(0, total_notes - len(recent_notes))

    if max_chars is None:
        return _render_projection(
            fact_lines,
            note_lines,
            omitted=notes_hidden_by_limit,
        )

    # 预算裁剪：优先放核心与排在前面的事实，再放近期经历；若发生截断，预留提示语空间。
    reserve = len(_OVERFLOW_HINT.format(omitted=max(1, len(all_facts) + total_notes))) + 2
    full_text = _render_projection(fact_lines, note_lines, omitted=notes_hidden_by_limit)
    if len(full_text) <= max_chars:
        return full_text

    inner_budget = max(0, max_chars - reserve)
    kept_facts: list[str] = []
    for line in fact_lines:
        candidate = _render_projection(kept_facts + [line], [], omitted=0)
        if len(candidate) <= inner_budget or not kept_facts:
            kept_facts.append(line)
        else:
            break

    kept_notes: list[str] = []
    if len(kept_facts) == len(fact_lines):
        for line in note_lines:
            candidate = _render_projection(kept_facts, kept_notes + [line], omitted=0)
            if len(candidate) <= inner_budget:
                kept_notes.append(line)
            else:
                break

    omitted = (len(fact_lines) - len(kept_facts)) + (total_notes - len(kept_notes))
    return _render_projection(kept_facts, kept_notes, omitted=omitted)


def _render_projection(
    fact_lines: list[str],
    note_lines: list[str],
    *,
    omitted: int = 0,
) -> str:
    lines: list[str] = []
    if fact_lines:
        lines.append("【当前事实】")
        lines.extend(fact_lines)
    if note_lines:
        if lines:
            lines.append("")
        lines.append("【最近经历】")
        lines.extend(note_lines)
    if omitted > 0:
        if lines:
            lines.append("")
        lines.append(_OVERFLOW_HINT.format(omitted=omitted))
    return "\n".join(lines)

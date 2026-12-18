"""写入规则只有三条。

1. 事实（fact）：同一个 (subject, attribute, applies_when) 只留一条生效记录。
   新值不同，就把旧记录标成 superseded，再插入新记录，supersede_of 指回旧记录。
2. 经历（note）：只追加，不退役别的记录。
3. 去掉首尾空白后内容相同：不新增，返回 noop。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

from canon.embed import Embedder, attach_embeddings
from canon.mode import FULL, CanonMode
from canon.models import MemoryRecord, WriteResult
from canon.store import Store


def write_memory(
    store: Store,
    *,
    kind: str,
    value: str,
    subject: str = "user",
    attribute: str = "",
    applies_when: str = "",
    source: str = "user_said",
    origin_text: str = "",
    observed_at: str | None = None,
    derived_from: str | None = None,
    embedder: Embedder | None = None,
    mode: CanonMode | None = None,
) -> WriteResult:
    mode = mode or FULL
    kind = kind.strip()
    value = _norm(value)
    subject = subject.strip() or "user"
    attribute = attribute.strip()
    applies_when = applies_when.strip()
    origin_text = origin_text.strip()
    if kind not in {"fact", "note"}:
        raise ValueError("kind 只能是 fact 或 note")
    if not value:
        raise ValueError("value 不能为空")
    if kind == "fact" and not mode.allow_fact:
        value = _as_note_text(attribute, applies_when, value)
        kind = "note"
        attribute = ""
        applies_when = ""
        derived_from = None
    if kind == "note" and not mode.allow_note:
        raise ValueError("当前模式只记录状态，不能写经历")
    if not mode.allow_links:
        derived_from = None
    source_note_id = _clean_derived_from(store, kind, derived_from)

    when = observed_at or _now()
    if kind == "note":
        existing = store.active_note_exact(value)
        if existing is not None:
            return WriteResult(op="noop", record=existing)
        record = _new_record(
            kind="note",
            value=value,
            subject=subject,
            attribute="",
            applies_when="",
            source=source,
            origin_text=origin_text,
            derived_from=None,
            when=when,
        )
        with store.transaction():
            store.insert(record)
        attach_embeddings(store, record, embedder)
        return WriteResult(op="add", record=record)

    if not attribute:
        raise ValueError("事实必须带 attribute")
    current = store.active_fact(subject, attribute, applies_when)
    if current is not None and _norm(current.value) == value:
        return WriteResult(op="noop", record=current)

    record = _new_record(
        kind="fact",
        value=value,
        subject=subject,
        attribute=attribute,
        applies_when=applies_when,
        source=source,
        origin_text=origin_text,
        derived_from=source_note_id,
        when=when,
    )
    retired_id = None
    with store.transaction():
        if current is not None:
            store.mark_superseded(current.id)
            record = replace(record, supersede_of=current.id)
            retired_id = current.id
        store.insert(record)
    op = "revise" if retired_id else "add"
    attach_embeddings(store, record, embedder)
    return WriteResult(op=op, record=record, retired_id=retired_id)


def format_write_result(result: WriteResult) -> str:
    record = result.record
    identity = f"id={record.id}"
    if result.op == "noop":
        label = record.attribute or "经历"
        return f"未变更：已有相同记录 {label} = {record.value}（{identity}）"
    if result.op == "revise":
        return (
            f"已改口：{record.attribute} = {record.value}"
            f"（{identity}，旧记录 {result.retired_id} 已退役）"
        )
    if record.kind == "note":
        return f"已记下经历：{record.value}（{identity}）"
    link = f"，derived_from={record.derived_from}" if record.derived_from else ""
    return f"已记下：{record.attribute} = {record.value}（{identity}{link}）"


def _new_record(
    *,
    kind: str,
    value: str,
    subject: str,
    attribute: str,
    applies_when: str,
    source: str,
    origin_text: str,
    derived_from: str | None,
    when: str,
) -> MemoryRecord:
    return MemoryRecord(
        id="mem_" + uuid4().hex[:12],
        kind=kind,
        value=value,
        subject=subject,
        attribute=attribute,
        applies_when=applies_when,
        source=source,
        origin_text=origin_text,
        status="active",
        supersede_of=None,
        derived_from=derived_from,
        created_at=when,
        observed_at=when,
    )


def _clean_derived_from(store: Store, kind: str, derived_from: str | None) -> str | None:
    note_id = (derived_from or "").strip()
    if not note_id:
        return None
    if kind != "fact":
        raise ValueError("derived_from 只能写在 fact 上，指向一条 note")
    source = store.get(note_id)
    if source is None or source.kind != "note":
        raise ValueError(f"derived_from 必须指向已存在的 note：{note_id}")
    return source.id


def _as_note_text(attribute: str, applies_when: str, value: str) -> str:
    label = attribute
    if applies_when:
        label = f"{label}（{applies_when}）" if label else applies_when
    if label:
        return f"{label}：{value}"
    return value


def _norm(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

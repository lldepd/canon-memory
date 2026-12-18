"""记忆记录。一条记录要么是会改口的事实，要么是只追加的经历。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    kind: str
    value: str
    subject: str
    attribute: str
    applies_when: str
    source: str
    origin_text: str
    status: str
    supersede_of: str | None
    derived_from: str | None
    created_at: str
    observed_at: str


@dataclass(frozen=True)
class WriteResult:
    op: str
    record: MemoryRecord
    retired_id: str | None = None

"""SQLite 存储。只负责建表和读写，不决定冲突怎么判。"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from canon.models import MemoryRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_record (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('fact', 'note')),
    subject TEXT NOT NULL,
    attribute TEXT NOT NULL DEFAULT '',
    applies_when TEXT NOT NULL DEFAULT '',
    value TEXT NOT NULL,
    source TEXT NOT NULL,
    origin_text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')),
    supersede_of TEXT,
    derived_from TEXT,
    consolidated_at TEXT,
    created_at TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    vec_value BLOB,
    vec_origin BLOB
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_fact
ON memory_record (subject, attribute, applies_when)
WHERE kind = 'fact' AND status = 'active';

CREATE TABLE IF NOT EXISTS memory_link (
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    rel TEXT NOT NULL CHECK (rel IN ('follows', 'alongside')),
    created_at TEXT NOT NULL,
    PRIMARY KEY (from_id, to_id, rel)
);
"""

_INSERT = """
INSERT INTO memory_record (
    id, kind, subject, attribute, applies_when, value, source,
    origin_text, status, supersede_of, derived_from, created_at, observed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _from_row(row: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord(
        id=row["id"],
        kind=row["kind"],
        value=row["value"],
        subject=row["subject"],
        attribute=row["attribute"],
        applies_when=row["applies_when"],
        source=row["source"],
        origin_text=row["origin_text"],
        status=row["status"],
        supersede_of=row["supersede_of"],
        derived_from=row["derived_from"] if "derived_from" in row.keys() else None,
        created_at=row["created_at"],
        observed_at=row["observed_at"],
    )


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # LangGraph 的工具节点会在另一条线程里调用写入，所以连接允许跨线程，再用锁串行化。
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._ensure_derived_from_column()
            self._ensure_consolidated_at_column()
            self._ensure_vector_columns()

    def _column_names(self) -> set[str]:
        return {row[1] for row in self._conn.execute("PRAGMA table_info(memory_record)").fetchall()}

    def _ensure_derived_from_column(self) -> None:
        if "derived_from" not in self._column_names():
            self._conn.execute("ALTER TABLE memory_record ADD COLUMN derived_from TEXT")

    def _ensure_consolidated_at_column(self) -> None:
        if "consolidated_at" not in self._column_names():
            self._conn.execute("ALTER TABLE memory_record ADD COLUMN consolidated_at TEXT")

    def _ensure_vector_columns(self) -> None:
        columns = self._column_names()
        if "vec_value" not in columns:
            self._conn.execute("ALTER TABLE memory_record ADD COLUMN vec_value BLOB")
        if "vec_origin" not in columns:
            self._conn.execute("ALTER TABLE memory_record ADD COLUMN vec_origin BLOB")

    def get(self, record_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_record WHERE id = ?",
                (record_id,),
            ).fetchone()
        return _from_row(row) if row else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextmanager
    def transaction(self):
        with self._lock:
            try:
                yield
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def insert(self, record: MemoryRecord) -> None:
        with self._lock:
            self._conn.execute(
                _INSERT,
                (
                    record.id,
                    record.kind,
                    record.subject,
                    record.attribute,
                    record.applies_when,
                    record.value,
                    record.source,
                    record.origin_text,
                    record.status,
                    record.supersede_of,
                    record.derived_from,
                    record.created_at,
                    record.observed_at,
                ),
            )

    def mark_superseded(self, record_id: str) -> None:
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE memory_record
                SET status = 'superseded'
                WHERE id = ? AND status = 'active'
                """,
                (record_id,),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"无法退役记录 {record_id}")

    def active_fact(self, subject: str, attribute: str, applies_when: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM memory_record
                WHERE kind = 'fact' AND status = 'active'
                  AND subject = ? AND attribute = ? AND applies_when = ?
                """,
                (subject, attribute, applies_when),
            ).fetchone()
        return _from_row(row) if row else None

    def active_facts(self) -> list[MemoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_record
                WHERE kind = 'fact' AND status = 'active'
                ORDER BY attribute, applies_when, id
                """
            ).fetchall()
        return [_from_row(row) for row in rows]

    def active_notes(self, *, limit: int = 8) -> list[MemoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_record
                WHERE kind = 'note' AND status = 'active'
                ORDER BY observed_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_from_row(row) for row in rows]

    def count_active_notes(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM memory_record WHERE kind = 'note' AND status = 'active'"
            ).fetchone()
        return int(row[0]) if row else 0

    def undistilled_notes(self, *, limit: int = 20) -> list[MemoryRecord]:
        """尚未提炼成状态的经历。取最近 limit 条，按时间从旧到新返回，便于后写的状态覆盖先写的。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_record
                WHERE kind = 'note' AND status = 'active'
                  AND consolidated_at IS NULL
                  AND id NOT IN (
                      SELECT derived_from FROM memory_record
                      WHERE kind = 'fact' AND derived_from IS NOT NULL
                  )
                ORDER BY observed_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        notes = [_from_row(row) for row in rows]
        notes.reverse()
        return notes

    def mark_consolidated(self, record_id: str, at: str) -> None:
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE memory_record
                SET consolidated_at = ?
                WHERE id = ? AND kind = 'note'
                """,
                (at, record_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"无法标记经历已蒸馏 {record_id}")
            self._conn.commit()

    def attach_derived_from(self, record_id: str, note_id: str) -> bool:
        """事实还没有来源经历时补上。已有来源则不改。"""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE memory_record
                SET derived_from = ?
                WHERE id = ? AND kind = 'fact' AND derived_from IS NULL
                """,
                (note_id, record_id),
            )
            self._conn.commit()
        return cursor.rowcount == 1

    def active_note_exact(self, value: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM memory_record
                WHERE kind = 'note' AND status = 'active' AND value = ?
                LIMIT 1
                """,
                (value,),
            ).fetchone()
        return _from_row(row) if row else None

    def all_records(self) -> list[MemoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_record ORDER BY created_at, id"
            ).fetchall()
        return [_from_row(row) for row in rows]

    def set_vectors(self, record_id: str, vec_value: bytes | None, vec_origin: bytes | None) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE memory_record
                SET vec_value = ?, vec_origin = ?
                WHERE id = ?
                """,
                (vec_value, vec_origin, record_id),
            )
            self._conn.commit()

    def get_vectors(self, record_id: str) -> tuple[bytes | None, bytes | None]:
        with self._lock:
            row = self._conn.execute(
                "SELECT vec_value, vec_origin FROM memory_record WHERE id = ?",
                (record_id,),
            ).fetchone()
        if row is None:
            return (None, None)
        return (row["vec_value"], row["vec_origin"])

    def vector_blobs(self, *, include_superseded: bool = False) -> dict[str, tuple[bytes | None, bytes | None]]:
        with self._lock:
            if include_superseded:
                rows = self._conn.execute(
                    "SELECT id, vec_value, vec_origin FROM memory_record"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, vec_value, vec_origin FROM memory_record
                    WHERE status = 'active'
                    """
                ).fetchall()
        return {row["id"]: (row["vec_value"], row["vec_origin"]) for row in rows}

    def search_pool(self, *, include_superseded: bool = False) -> list[MemoryRecord]:
        """检索候选集：默认仅 active；include_superseded 时含已退役 fact/note。"""
        with self._lock:
            if include_superseded:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memory_record
                    ORDER BY observed_at DESC, id DESC
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memory_record
                    WHERE status = 'active'
                    ORDER BY observed_at DESC, id DESC
                    """
                ).fetchall()
        return [_from_row(row) for row in rows]

    def add_link(self, from_id: str, to_id: str, rel: str, created_at: str) -> bool:
        """写入一条横向边。已存在则返回 False。"""
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO memory_link (from_id, to_id, rel, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (from_id, to_id, rel, created_at),
            )
            self._conn.commit()
        return cursor.rowcount == 1

    def links_touching(self, record_id: str) -> list[tuple[str, str, str]]:
        """返回 (from_id, to_id, rel)，包含以该记录为任一端的边。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT from_id, to_id, rel FROM memory_link
                WHERE from_id = ? OR to_id = ?
                ORDER BY created_at, from_id, to_id, rel
                """,
                (record_id, record_id),
            ).fetchall()
        return [(row["from_id"], row["to_id"], row["rel"]) for row in rows]

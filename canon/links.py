"""横向关联。

follows：后一段经历指向前一段经历。两条都必须是 note。
alongside：两个同时成立的状态。两条都必须是 fact，没有方向。
fact 指向 note 仍用 derived_from，不写在这张表里。
"""

from __future__ import annotations

from datetime import datetime, timezone

from canon.mode import FULL, CanonMode
from canon.store import Store

REL_FOLLOWS = "follows"
REL_ALONGSIDE = "alongside"


def link_memories(
    store: Store,
    from_id: str,
    to_id: str,
    rel: str,
    *,
    mode: CanonMode | None = None,
) -> str:
    if not (mode or FULL).allow_links:
        return "当前模式不记录关联。"
    left_id = from_id.strip()
    right_id = to_id.strip()
    relation = rel.strip()
    if relation not in {REL_FOLLOWS, REL_ALONGSIDE}:
        raise ValueError("rel 只能是 follows 或 alongside")
    if not left_id or not right_id:
        raise ValueError("from_id 和 to_id 都不能为空")
    if left_id == right_id:
        raise ValueError("不能把一条记录关联到它自己")

    left = store.get(left_id)
    right = store.get(right_id)
    if left is None or right is None:
        missing = left_id if left is None else right_id
        raise ValueError(f"找不到记录：{missing}")

    if relation == REL_FOLLOWS:
        if left.kind != "note" or right.kind != "note":
            raise ValueError("follows 只能连接两条经历（note）")
        stored_from, stored_to = left.id, right.id
    else:
        if left.kind != "fact" or right.kind != "fact":
            raise ValueError("alongside 只能连接两条状态（fact）")
        stored_from, stored_to = sorted((left.id, right.id))

    created = store.add_link(stored_from, stored_to, relation, _now())
    if not created:
        return f"未变更：{stored_from} {relation} {stored_to} 已存在"
    if relation == REL_FOLLOWS:
        return f"已关联：{stored_from} follows {stored_to}（后一段经历接着前一段）"
    return f"已关联：{stored_from} alongside {stored_to}（两个状态并列）"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

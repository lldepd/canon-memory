"""关键词加双向量的混合检索。没有查询向量时退回纯关键词。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from canon.embed import Embedder, cosine, pack_vector, unpack_vector
from canon.mode import FULL, CanonMode
from canon.models import MemoryRecord
from canon.store import Store

_TOKEN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)

# 词法、结论向量、原话向量。没有原话向量时，原话权重并回结论向量。
DEFAULT_WEIGHTS = (0.35, 0.45, 0.20)
DEFAULT_TAU = 0.55


@dataclass(frozen=True)
class SearchHit:
    record: MemoryRecord
    score: float


def search_memory(
    store: Store,
    query: str,
    *,
    limit: int = 10,
    include_history: bool = False,
    embedder: Embedder | None = None,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    tau: float = DEFAULT_TAU,
    mode: CanonMode | None = None,
) -> str:
    """返回给模型看的检索结果文本。"""
    tokens = _tokenize(query)
    if not tokens:
        return "检索失败：query 不能为空。"

    hits = _rank(
        store,
        query,
        tokens,
        include_history=include_history,
        limit=limit,
        embedder=embedder,
        weights=mode.weights if mode is not None else weights,
        tau=tau,
        mode=mode or FULL,
    )
    if not hits:
        return f"未找到与「{query.strip()}」相关的记忆。"

    lines = [f"共 {len(hits)} 条（query={query.strip()}）：", ""]
    for index, hit in enumerate(hits, start=1):
        lines.append(_format_hit(index, hit.record, store, show_links=(mode or FULL).allow_links))
        if index != len(hits):
            lines.append("")
    return "\n".join(lines)


def _rank(
    store: Store,
    query: str,
    tokens: list[str],
    *,
    include_history: bool,
    limit: int,
    embedder: Embedder | None,
    weights: tuple[float, float, float],
    tau: float,
    mode: CanonMode,
) -> list[SearchHit]:
    pool = [
        record
        for record in store.search_pool(include_superseded=include_history)
        if _visible(record, mode)
    ]
    want_vectors = mode.use_value or mode.use_origin
    query_vec = _query_vector(query, embedder) if want_vectors else None
    blobs = store.vector_blobs(include_superseded=include_history) if query_vec is not None else {}
    scored: list[SearchHit] = []
    for record in pool:
        lexical = _lexical_ratio(record, tokens) if mode.use_lexical else 0.0
        if query_vec is None:
            score = lexical if lexical > 0 else None
        else:
            vec_value, vec_origin = blobs.get(record.id, (None, None))
            cos_value = _cosine_or_none(query_vec, unpack_vector(vec_value)) if mode.use_value else None
            cos_origin = _cosine_or_none(query_vec, unpack_vector(vec_origin)) if mode.use_origin else None
            score = hybrid_score(
                lexical=lexical,
                cos_value=cos_value,
                cos_origin=cos_origin,
                weights=weights,
                tau=tau,
            )
        if score is not None:
            scored.append(SearchHit(record=record, score=score))
    scored.sort(key=lambda item: (-item.score, item.record.observed_at, item.record.id))
    return scored[: max(1, min(limit, 50))]


def hybrid_score(
    *,
    lexical: float,
    cos_value: float | None,
    cos_origin: float | None,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    tau: float = DEFAULT_TAU,
) -> float | None:
    """三路加权。字面分为 0 时，最高向量分达不到 tau 就不召回。"""
    w_lex, w_val, w_orig = weights
    has_value = cos_value is not None
    has_origin = cos_origin is not None
    if has_value and not has_origin:
        w_val += w_orig
        w_orig = 0.0
    elif has_origin and not has_value:
        w_orig += w_val
        w_val = 0.0

    if lexical <= 0:
        best = max((item for item in (cos_value, cos_origin) if item is not None), default=None)
        if best is None or best < tau:
            return None

    score = w_lex * lexical
    if cos_value is not None:
        score += w_val * cos_value
    if cos_origin is not None:
        score += w_orig * cos_origin
    if lexical > 0 and score <= 0:
        return w_lex * lexical
    if score <= 0:
        return None
    return score


def _lexical_ratio(record: MemoryRecord, tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    haystack = _haystack(record)
    return sum(1 for token in tokens if token in haystack) / len(tokens)


def _query_vector(query: str, embedder: Embedder | None) -> list[float] | None:
    if embedder is None:
        return None
    try:
        vectors = embedder.embed([query.strip()])
    except Exception:
        return None
    if not vectors:
        return None
    return unpack_vector(pack_vector(vectors[0]))


def _cosine_or_none(query_vec: list[float], stored: list[float] | None) -> float | None:
    if stored is None:
        return None
    return cosine(query_vec, stored)


def _haystack(record: MemoryRecord) -> str:
    parts = [record.kind, record.attribute, record.applies_when, record.value, record.origin_text]
    return " ".join(part for part in parts if part).casefold()


def _tokenize(query: str) -> list[str]:
    return [token.casefold() for token in _TOKEN.findall(query.strip()) if token.strip()]


def _visible(record: MemoryRecord, mode: CanonMode) -> bool:
    if record.kind == "fact":
        return mode.allow_fact
    return mode.allow_note


def _format_hit(index: int, record: MemoryRecord, store: Store, *, show_links: bool) -> str:
    status_note = ""
    if record.status == "superseded":
        status_note = "（已退役，仅供回顾）"
    elif record.kind == "note":
        status_note = "（经历）"
    links = _link_lines(store, record.id) if show_links else ""
    origin = _origin_line(record)
    if record.kind == "fact":
        label = record.attribute or "fact"
        if record.applies_when:
            label = f"{label}（{record.applies_when}）"
        line = f"{index}. [fact{status_note}] {label}：{record.value}（id={record.id}）"
        if origin:
            line += f"\n{origin}"
        if show_links and record.derived_from:
            source = store.get(record.derived_from)
            if source is not None:
                line += f"\n   来自经历 {source.id}：{source.value}"
                source_origin = _origin_line(source, indent="   ")
                if source_origin:
                    line += f"\n{source_origin}"
        return line + links
    line = f"{index}. [note{status_note}] {record.value}（id={record.id}）"
    if origin:
        line += f"\n{origin}"
    return line + links


def _origin_line(record: MemoryRecord, *, indent: str = "   ") -> str:
    origin = (record.origin_text or "").strip()
    if not origin:
        return ""
    if origin.casefold() == (record.value or "").strip().casefold():
        return ""
    return f"{indent}原话：{origin}"


def _link_lines(store: Store, record_id: str) -> str:
    lines: list[str] = []
    for from_id, to_id, rel in store.links_touching(record_id):
        if rel == "follows" and record_id == from_id:
            other = store.get(to_id)
            label = "接着之前的经历"
        elif rel == "follows" and record_id == to_id:
            other = store.get(from_id)
            label = "后续经历"
        else:
            other_id = to_id if record_id == from_id else from_id
            other = store.get(other_id)
            label = "并列状态"
        if other is None:
            continue
        lines.append(f"\n   {label} {other.id}：{other.value}")
        origin = _origin_line(other, indent="   ")
        if origin:
            lines.append(f"\n{origin}")
    return "".join(lines)

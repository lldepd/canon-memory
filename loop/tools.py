"""Agent 可调用的记忆工具：写、读摘要、按关键词搜、蒸馏经历。"""

from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool

from canon.consolidate import consolidate, format_consolidate_report
from canon.embed import Embedder
from canon.links import link_memories
from canon.mode import FULL, CanonMode
from canon.project import project_memory
from canon.search import search_memory
from canon.store import Store
from canon.writer import format_write_result, write_memory


def make_tools(
    store: Store,
    *,
    extractor=None,
    embedder: Embedder | None = None,
    mode: CanonMode | None = None,
):
    mode = mode or FULL

    @tool
    def memory_add(
        kind: Annotated[str, "fact 或 note"],
        value: Annotated[str, "要记住的内容"],
        attribute: Annotated[str, "fact 必填，英文小写蛇形，如 residence"] = "",
        applies_when: Annotated[str, "可选条件，如 morning；没有就留空"] = "",
        origin_text: Annotated[str, "用户原话，可空"] = "",
        derived_from: Annotated[
            str,
            "可选。仅 fact 使用：指向本轮或之前记下的 note id。想立刻把经历蒸馏成状态时才填；只记故事就不要填。",
        ] = "",
    ) -> str:
        """写入长期记忆。fact 是当前状态，新值会退役旧值。note 是经历，只追加。"""
        try:
            result = write_memory(
                store,
                kind=kind,
                value=value,
                attribute=attribute,
                applies_when=applies_when,
                origin_text=origin_text,
                derived_from=derived_from or None,
                embedder=embedder,
                mode=mode,
            )
        except ValueError as exc:
            return f"写入失败：{exc}"
        return format_write_result(result)

    @tool
    def memory_get() -> str:
        """读取当前摘要：全部 active 事实 + 最近若干条经历（与 system 里【当前记忆】同源）。"""
        return project_memory(store, mode=mode)

    @tool
    def memory_search(
        query: Annotated[str, "检索关键词或短语，如 通勤 上海 饮食"],
        limit: Annotated[int, "最多返回几条，默认 10"] = 10,
        include_history: Annotated[
            bool, "是否包含已退役（superseded）记录，用于查改口前的旧事实"
        ] = False,
    ) -> str:
        """按关键词在记忆里搜索。回答依赖某段过去经历或细节、且【当前记忆】里没有时，先搜再答。"""
        return search_memory(
            store,
            query,
            limit=limit,
            include_history=include_history,
            embedder=embedder,
            mode=mode,
        )

    @tool
    def memory_link(
        from_id: Annotated[str, "起点记录 id"],
        to_id: Annotated[str, "终点记录 id"],
        rel: Annotated[str, "follows：后一段经历接着前一段；alongside：两个状态并列"],
    ) -> str:
        """连接两条已经记下的记忆。follows 只用于两条经历，alongside 只用于两条状态。"""
        try:
            return link_memories(store, from_id, to_id, rel, mode=mode)
        except ValueError as exc:
            return f"关联失败：{exc}"

    @tool
    def memory_consolidate(
        limit: Annotated[int, "最多蒸馏几条尚未提炼的经历，默认 8"] = 8,
    ) -> str:
        """把还没提炼成状态的近期经历蒸馏成 fact，并填上 derived_from。只记了经历、或用户要求整理记忆时调用。"""
        if extractor is None:
            return "蒸馏失败：当前没有可用的抽取模型。"
        report = consolidate(store, extractor, limit=limit, embedder=embedder, mode=mode)
        return format_consolidate_report(report)

    tools = [memory_add, memory_get, memory_search]
    if mode.allow_links:
        tools.append(memory_link)
    if mode.allow_fact and mode.allow_note:
        tools.append(memory_consolidate)
    return tools

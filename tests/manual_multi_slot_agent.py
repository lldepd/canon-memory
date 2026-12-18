#!/usr/bin/env python3
"""真模型走 Agent，验证 applies_when 多槽并存 vs 同槽无脑 supersede。

需配置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY。不走 pytest 默认可直接当脚本跑：

    python tests/manual_multi_slot_agent.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canon.mode import FULL
from canon.project import project_memory
from canon.store import Store
from loop.consolidate_llm import LlmFactExtractor
from loop.graph import build_agent, run_conversation
from loop.llm import load_local_env, make_chat_model, make_embedder


def _facts_table(store: Store) -> str:
    lines = ["subject | attribute | applies_when | value | status"]
    for r in sorted(store.all_records(), key=lambda x: (x.attribute, x.applies_when, x.created_at)):
        if r.kind != "fact":
            continue
        lines.append(f"{r.subject} | {r.attribute} | {r.applies_when!r} | {r.value} | {r.status}")
    return "\n".join(lines)


def _tool_calls_summary(messages) -> list[str]:
    out: list[str] = []
    for m in messages:
        calls = getattr(m, "tool_calls", None) or []
        for c in calls:
            if c.get("name") != "memory_add":
                continue
            args = c.get("args") or {}
            out.append(
                f"memory_add kind={args.get('kind')!r} attribute={args.get('attribute')!r} "
                f"applies_when={args.get('applies_when')!r} value={args.get('value')!r}"
            )
    return out


def run_probe(
    title: str,
    turns: list[str],
    question: str,
    *,
    store: Store,
    app,
) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    for i, text in enumerate(turns, 1):
        print(f"\n--- 铺垫 {i}: {text}")
        state, _ = run_conversation(app, [text], recursion_limit=24)
        adds = _tool_calls_summary(state["messages"])[-3:]
        for line in adds:
            print(f"  工具: {line}")
        active = [r for r in store.all_records() if r.kind == "fact" and r.status == "active"]
        print(f"  当前 active fact 数: {len(active)}")
    print(f"\n--- 提问: {question}")
    state, replies = run_conversation(app, [question], recursion_limit=24)
    print(f"回答: {replies[-1] if replies else '(空)'}")
    print("\n--- project 摘要 ---")
    print(project_memory(store))
    print("\n--- fact 表 ---")
    print(_facts_table(store))


def main() -> int:
    load_local_env()
    model = make_chat_model()
    embedder = make_embedder()
    extractor = LlmFactExtractor(model)
    mode = FULL

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.db"
        store = Store(path)
        app = build_agent(model, store, extractor=extractor, embedder=embedder, mode=mode)
        try:
            run_probe(
                "A · 条件并存（工作日 / 周末住址）",
                [
                    "我工作日住在深圳南山方便上班。",
                    "但每到周末和节假日我都会回珠海住。",
                ],
                "我工作日和周末分别住在哪里？",
                store=store,
                app=app,
            )

            store.close()
            path2 = Path(tmp) / "probe2.db"
            store2 = Store(path2)
            app2 = build_agent(model, store2, extractor=extractor, embedder=embedder, mode=mode)
            run_probe(
                "B · 同槽不同拼写（应观察是否无脑 supersede）",
                [
                    "大家可以叫我 Frank Martinez。",
                    "我的全名其实叫 Francisco Martinez。",
                ],
                "我到底叫什么？请把你知道的名字都说一下。",
                store=store2,
                app=app2,
            )
            store2.close()
        finally:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
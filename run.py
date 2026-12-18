"""最小记忆 Agent 的命令行入口。

离线看循环：
    python run.py --demo

接真模型聊天：
    python run.py

把还没提炼的经历蒸馏成状态：
    python run.py --consolidate
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from canon.consolidate import consolidate, format_consolidate_report
from canon.mode import describe_mode, mode_from_env, resolve_mode
from canon.project import project_memory
from canon.store import Store
from loop.consolidate_llm import LlmFactExtractor
from loop.demo import DEMO_TURNS, DemoModel
from loop.graph import build_agent, message_text, run_conversation
from loop.llm import load_local_env, make_chat_model, make_embedder
from loop.session_store import clear_session, default_session_json, load_session, save_session


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        print("需要 Python 3.11+。请用 .venv/bin/python 运行。", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(description="最小 LangGraph 记忆 Agent")
    parser.add_argument(
        "--db",
        default=os.environ.get("CANON_DB_PATH", str(ROOT / "data" / "memory.db")),
        help="SQLite 路径",
    )
    parser.add_argument("--demo", action="store_true", help="不联网，用内置假模型走一遍改口和经历")
    parser.add_argument("--show", action="store_true", help="只打印当前记忆")
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="扫描尚未提炼的经历，抽出状态并写上 derived_from",
    )
    parser.add_argument("--limit", type=int, default=20, help="--consolidate 最多处理几条经历")
    parser.add_argument(
        "--session",
        default=os.environ.get("CANON_SESSION_PATH", str(default_session_json(ROOT))),
        help="开发会话 JSON 路径（同目录自动生成 dev_session.md 摘要）",
    )
    parser.add_argument("--fresh", action="store_true", help="忽略已有会话，从空对话开始")
    parser.add_argument("--mode", choices=["full", "no_state", "no_note", "no_link"], default=None, help="覆盖 CANON_MODE")
    parser.add_argument("--retrieval", choices=["lex", "value", "dual"], default=None, help="覆盖 CANON_RETRIEVAL")
    args = parser.parse_args(argv)

    load_local_env()
    try:
        mode = _selected_mode(args.mode, args.retrieval)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    store = Store(args.db)
    try:
        if args.show:
            print(project_memory(store, mode=mode))
            return 0
        if args.demo:
            _run_demo(store)
            return 0
        print(describe_mode(mode))
        model = make_chat_model()
        embedder = make_embedder()
        extractor = LlmFactExtractor(model)
        if args.consolidate:
            print(format_consolidate_report(consolidate(store, extractor, limit=args.limit, embedder=embedder, mode=mode)))
            return 0
        app = build_agent(model, store, extractor=extractor, embedder=embedder, mode=mode)
        session_path = Path(args.session)
        if args.fresh:
            clear_session(session_path)
        _interactive(app, store, session_path, extractor, embedder, mode)
        return 0
    finally:
        store.close()


def _run_demo(store: Store) -> None:
    print("离线演示，不调用大模型。")
    print("循环：START → agent → tools → agent → END")
    app = build_agent(DemoModel(), store)
    _state, replies = run_conversation(app, DEMO_TURNS)
    for turn, reply in zip(DEMO_TURNS, replies):
        print(f"\n你：{turn}")
        print(f"助手：{reply}")
    print("\n--- 当前记忆 ---")
    print(project_memory(store))


def _prepare_readline() -> None:
    """让退格一次删掉整个汉字。

    GNU readline 默认 ``convert-meta on``，会把 UTF-8 的高位字节拆开。
    一个汉字在屏幕上占两列，退格却只擦掉一列，删到最后总会剩一个空格；
    这时缓冲区里还是残缺的 UTF-8，直接回车会解码失败。
    """
    try:
        import readline
    except ImportError:
        return
    if "libedit" in (readline.__doc__ or ""):
        return
    readline.parse_and_bind("set convert-meta off")
    readline.parse_and_bind("set input-meta on")
    readline.parse_and_bind("set output-meta on")


def _read_user_line(prompt: str) -> str:
    _prepare_readline()
    return input(prompt).strip()


def _selected_mode(mode_name: str | None, retrieval_name: str | None):
    mode = mode_from_env()
    if mode_name is None and retrieval_name is None:
        return mode
    weights = mode.weights if mode.retrieval == "custom" and retrieval_name is None else None
    retrieval = retrieval_name or ("dual" if mode.retrieval == "custom" else mode.retrieval)
    return resolve_mode(mode_name or mode.name, retrieval, weights)


def _interactive(app, store: Store, session_path: Path, extractor, embedder=None, mode=None) -> None:
    print("输入 exit 结束；/memory 看长期记忆；/consolidate 蒸馏未提炼的经历；/clear 只清空对话上下文（不动 memory.db）。")
    messages = []
    if session_path.is_file():
        try:
            messages = load_session(session_path)
            if messages:
                print(f"已恢复会话：{session_path}（{len(messages)} 条消息）")
                print(f"可读摘要：{session_path.with_suffix('.md')}")
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"会话文件损坏，将从空对话开始：{exc}", file=sys.stderr)
    state = {"messages": messages}

    def persist(note: str = "") -> None:
        save_session(session_path, state["messages"], note=note)

    while True:
        try:
            text = _read_user_line("你：")
        except (EOFError, KeyboardInterrupt):
            print()
            persist(note="interrupt")
            return
        if text in {"exit", "quit", "q"}:
            persist(note="exit")
            return
        if not text:
            continue
        if text == "/memory":
            print(project_memory(store, mode=mode))
            continue
        if text == "/consolidate":
            print(format_consolidate_report(consolidate(store, extractor, embedder=embedder, mode=mode)))
            continue
        if text == "/clear":
            state = {"messages": []}
            clear_session(session_path)
            print("已清空对话上下文（长期记忆仍在 memory.db）。")
            continue
        state, replies = run_conversation(app, [text], state=state)
        print(f"助手：{replies[-1] or message_text(state['messages'][-1])}")
        persist(note="turn")


if __name__ == "__main__":
    raise SystemExit(main())

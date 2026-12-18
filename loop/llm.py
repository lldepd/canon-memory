"""接一个 OpenAI 兼容的聊天模型。没配密钥时，用 run.py --demo 即可离线跑通循环。"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def load_local_env() -> None:
    for path in (_ROOT / ".env", _ROOT / "secrets" / ".env"):
        _load_env_file(path)


def make_chat_model():
    load_local_env()
    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY 或 OPENAI_API_KEY。可以先跑 python run.py --demo。")

    from langchain_openai import ChatOpenAI

    base_url = (
        os.environ.get("CANON_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    model_name = os.environ.get("CANON_MODEL") or os.environ.get("DASHSCOPE_MODEL") or "qwen-plus"
    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=300,
        max_retries=2,
    )


def make_embedder():
    """与聊天模型共用密钥和 base_url。没密钥时返回 None，检索退回关键词。"""
    load_local_env()
    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None

    from canon.embed import EMBED_DIM, DEFAULT_EMBED_MODEL, DashScopeEmbedder

    base_url = (
        os.environ.get("CANON_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    model_name = os.environ.get("CANON_EMBED_MODEL") or DEFAULT_EMBED_MODEL
    try:
        dimensions = int(os.environ.get("CANON_EMBED_DIM") or EMBED_DIM)
    except ValueError:
        dimensions = EMBED_DIM
    return DashScopeEmbedder(
        api_key=api_key,
        base_url=base_url,
        model=model_name,
        dimensions=dimensions,
    )


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        key, value = parsed
        os.environ.setdefault(key, value)


def _parse_env_line(line: str) -> tuple[str, str] | None:
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("export "):
        text = text[len("export ") :].strip()
    if "=" not in text:
        return None
    key, value = text.split("=", 1)
    key = key.strip()
    value = value.strip().strip("'").strip('"')
    if not key:
        return None
    return key, value

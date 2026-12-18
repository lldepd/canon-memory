"""架构与检索开关。

CANON_MODE 决定记什么、连什么；CANON_RETRIEVAL 或三项权重决定怎么搜。
默认 full + dual。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

MODES = ("full", "no_state", "no_note", "no_link")
RETRIEVALS = ("lex", "value", "dual")

_PRESETS: dict[str, tuple[float, float, float]] = {
    "lex": (1.0, 0.0, 0.0),
    "value": (0.0, 1.0, 0.0),
    "dual": (0.35, 0.45, 0.20),
}


@dataclass(frozen=True)
class CanonMode:
    name: str = "full"
    retrieval: str = "dual"
    weights: tuple[float, float, float] = _PRESETS["dual"]
    use_lexical: bool = True
    use_value: bool = True
    use_origin: bool = True

    @property
    def allow_fact(self) -> bool:
        return self.name != "no_state"

    @property
    def allow_note(self) -> bool:
        return self.name != "no_note"

    @property
    def allow_links(self) -> bool:
        return self.name != "no_link"


FULL = CanonMode()


def resolve_mode(
    name: str = "full",
    retrieval: str = "dual",
    weights: tuple[float, float, float] | None = None,
) -> CanonMode:
    """name 是架构，retrieval 是预设通道。显式 weights 盖过预设。"""
    mode_name = name.strip() or "full"
    retrieval_name = retrieval.strip() or "dual"
    if mode_name not in MODES:
        raise ValueError(f"CANON_MODE 只能是 {' / '.join(MODES)}：{mode_name}")
    if retrieval_name == "joint":
        raise ValueError("CANON_RETRIEVAL=joint 还没实现，留到精排任务再开")
    if retrieval_name not in RETRIEVALS:
        raise ValueError(f"CANON_RETRIEVAL 只能是 {' / '.join(RETRIEVALS)}：{retrieval_name}")

    chosen = _PRESETS[retrieval_name] if weights is None else tuple(weights)
    if len(chosen) != 3 or any(weight < 0 for weight in chosen) or sum(chosen) == 0:
        raise ValueError("检索权重需要三个非负数，且不能全为 0")
    w_lex, w_val, w_orig = chosen
    return CanonMode(
        name=mode_name,
        retrieval="custom" if weights is not None else retrieval_name,
        weights=(w_lex, w_val, w_orig),
        use_lexical=w_lex > 0,
        use_value=w_val > 0,
        use_origin=w_orig > 0,
    )


def mode_from_env() -> CanonMode:
    name = os.environ.get("CANON_MODE") or "full"
    retrieval = os.environ.get("CANON_RETRIEVAL") or "dual"
    return resolve_mode(name, retrieval, _weights_from_env())


def describe_mode(mode: CanonMode) -> str:
    w_lex, w_val, w_orig = mode.weights
    return (
        f"消融模式 {mode.name}，检索 {mode.retrieval}"
        f"（lex={w_lex:g}, value={w_val:g}, origin={w_orig:g}）"
    )


def _weights_from_env() -> tuple[float, float, float] | None:
    raw = [os.environ.get(key) for key in ("CANON_W_LEX", "CANON_W_VAL", "CANON_W_ORIG")]
    if all(item is None or not item.strip() for item in raw):
        return None
    if any(item is None or not item.strip() for item in raw):
        raise ValueError("CANON_W_LEX、CANON_W_VAL、CANON_W_ORIG 需要同时设置")
    try:
        return tuple(float(item) for item in raw)  # type: ignore[misc]
    except ValueError as exc:
        raise ValueError("检索权重必须是数字") from exc

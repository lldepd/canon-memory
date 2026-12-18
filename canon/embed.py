"""把记忆文本编成向量。

默认走 DashScope 的 OpenAI 兼容 embeddings 接口。没密钥、超时或返回异常时，
调用方应退回纯关键词检索，而不是让写入或查询失败。
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
from array import array
from collections.abc import Callable
from typing import Protocol

from canon.models import MemoryRecord
from canon.store import Store

EMBED_DIM = 768
DEFAULT_EMBED_MODEL = "text-embedding-v4"
DEFAULT_TIMEOUT_SECONDS = 8.0

_Opener = Callable[..., object]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]] | None:
        """一条文本一个向量。失败时返回 None，让上层降级。"""


def value_text(record: MemoryRecord) -> str:
    """结论向量的输入：槽位名 + 条件 + 短结论，不掺入口语原话。"""
    parts = [record.attribute.strip(), record.applies_when.strip(), record.value.strip()]
    return " ".join(part for part in parts if part)


def origin_embed_text(record: MemoryRecord) -> str | None:
    """原话与结论相同、或原话为空时不单独编码。"""
    origin = record.origin_text.strip()
    if not origin:
        return None
    if origin.casefold() == record.value.strip().casefold():
        return None
    return origin


def pack_vector(values: list[float]) -> bytes | None:
    """L2 归一化后按 float32 打包。零向量没有方向，返回 None。"""
    unit = _l2_normalize(values)
    if unit is None:
        return None
    return array("f", unit).tobytes()


def unpack_vector(blob: bytes | memoryview | None) -> list[float] | None:
    if not blob:
        return None
    try:
        buf = array("f")
        buf.frombytes(bytes(blob))
    except (BufferError, ValueError):
        return None
    if not buf:
        return None
    return list(buf)


def cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    return math.fsum(x * y for x, y in zip(left, right))


def fake_embed(texts: list[str], *, dim: int = EMBED_DIM) -> list[list[float]]:
    """确定性假向量。相同文本得到相同单位向量，测试不联网。"""
    return [_fake_vector(text, dim) for text in texts]


class HashEmbedder:
    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return fake_embed(texts, dim=self.dim)


class DashScopeEmbedder:
    """POST {base_url}/embeddings，鉴权与聊天接口相同。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str = DEFAULT_EMBED_MODEL,
        dimensions: int = EMBED_DIM,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        opener: _Opener | None = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.timeout = timeout
        self._api_key = api_key
        self._url = base_url.rstrip("/") + "/embeddings"
        self._opener = opener or urllib.request.urlopen

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not texts or any(not text.strip() for text in texts):
            return None
        body = {
            "model": self.model,
            "input": texts,
            "dimensions": self.dimensions,
            "encoding_format": "float",
        }
        request = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._opener(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        return _vectors_from_payload(payload, len(texts))


def attach_embeddings(store: Store, record: MemoryRecord, embedder: Embedder | None) -> None:
    """给刚写下的记录补向量。编码失败就留空，记录本身仍然有效。"""
    if embedder is None:
        return
    conclusion = value_text(record)
    if not conclusion:
        return
    origin = origin_embed_text(record)
    texts = [conclusion] if origin is None else [conclusion, origin]
    try:
        vectors = embedder.embed(texts)
    except Exception:
        return
    if not vectors or len(vectors) != len(texts):
        return
    packed_value = pack_vector(vectors[0])
    if packed_value is None:
        return
    packed_origin = pack_vector(vectors[1]) if origin is not None else None
    try:
        store.set_vectors(record.id, packed_value, packed_origin)
    except Exception:
        return


def _vectors_from_payload(payload: dict, expected: int) -> list[list[float]] | None:
    data = payload.get("data")
    if not isinstance(data, list) or len(data) < expected:
        return None
    ordered = sorted(
        (item for item in data if isinstance(item, dict)),
        key=lambda item: item.get("index", 0),
    )
    if len(ordered) < expected:
        return None
    vectors: list[list[float]] = []
    for item in ordered[:expected]:
        embedding = item.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            return None
        try:
            vectors.append([float(number) for number in embedding])
        except (TypeError, ValueError):
            return None
    return vectors


def _l2_normalize(values: list[float]) -> list[float] | None:
    if not values:
        return None
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm == 0:
        return None
    return [value / norm for value in values]


def _fake_vector(text: str, dim: int) -> list[float]:
    if dim < 1:
        raise ValueError("dim 必须为正")
    acc = [0.0] * dim
    for piece in _char_pieces(text):
        digest = hashlib.sha256(piece.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        acc[bucket] += sign
    unit = _l2_normalize(acc)
    if unit is None:
        acc[0] = 1.0
        return acc
    return unit


def _char_pieces(text: str) -> list[str]:
    compact = "".join(text.split()).casefold()
    if not compact:
        return ["empty"]
    grams = [compact[i : i + 2] for i in range(len(compact) - 1)]
    return grams or [compact]

"""双向量存储与三路加权检索。全程不联网。"""

import json
import math
import sqlite3

import pytest

from canon.embed import DashScopeEmbedder, fake_embed, unpack_vector
from canon.search import hybrid_score, search_memory
from canon.store import Store
from canon.writer import write_memory
from loop.tools import make_tools


def _axis(index: int, dim: int = 4) -> list[float]:
    values = [0.0] * dim
    values[index] = 1.0
    return values


class MapEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            if text not in self.mapping:
                return None
            vectors.append(self.mapping[text])
        return vectors


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def test_fake_embed_is_a_stable_unit_vector():
    first = fake_embed(["鸭梨"])[0]
    assert fake_embed(["鸭梨"])[0] == first
    assert len(first) == 768
    assert math.sqrt(sum(value * value for value in first)) == pytest.approx(1.0)
    assert fake_embed(["香蕉"])[0] != first


def test_hybrid_score_folds_missing_origin_and_applies_tau():
    assert hybrid_score(lexical=0, cos_value=1.0, cos_origin=None) == pytest.approx(0.65)
    assert hybrid_score(lexical=0, cos_value=0.0, cos_origin=1.0) == pytest.approx(0.20)
    assert hybrid_score(lexical=0, cos_value=0.4, cos_origin=None) is None
    assert hybrid_score(lexical=1, cos_value=0.4, cos_origin=None) == pytest.approx(0.35 + 0.65 * 0.4)


def test_write_stores_value_vector_and_skips_same_origin(tmp_path):
    store = Store(tmp_path / "memory.db")
    embedder = MapEmbedder({"coffee_intake 戒掉咖啡": _axis(0)})
    same = write_memory(
        store,
        kind="fact",
        attribute="coffee_intake",
        value="戒掉咖啡",
        origin_text="戒掉咖啡",
        embedder=embedder,
    )
    vec_value, vec_origin = store.get_vectors(same.record.id)
    assert unpack_vector(vec_value) == pytest.approx(_axis(0))
    assert vec_origin is None
    assert embedder.calls == [["coffee_intake 戒掉咖啡"]]

    detailed = MapEmbedder(
        {
            "coffee_intake 胃炎 戒掉咖啡": _axis(1),
            "医生说先别喝咖啡了": _axis(0),
        }
    )
    other = write_memory(
        store,
        kind="fact",
        attribute="coffee_intake",
        value="戒掉咖啡",
        applies_when="胃炎",
        origin_text="医生说先别喝咖啡了",
        embedder=detailed,
    )
    _, origin = store.get_vectors(other.record.id)
    assert origin is not None
    assert detailed.calls == [["coffee_intake 胃炎 戒掉咖啡", "医生说先别喝咖啡了"]]
    store.close()


def test_vector_recall_ranks_value_above_origin_and_ignores_weak_cosine(tmp_path):
    store = Store(tmp_path / "memory.db")
    embedder = MapEmbedder(
        {
            "residence 深圳": _axis(0),
            "coffee_intake 戒掉咖啡": _axis(1),
            "医生说先别喝咖啡了": _axis(0),
            "饮品禁忌": _axis(0),
            "book_preference 科幻": [0.4, math.sqrt(0.84), 0.0, 0.0],
        }
    )
    write_memory(
        store,
        kind="fact",
        attribute="coffee_intake",
        value="戒掉咖啡",
        origin_text="医生说先别喝咖啡了",
        embedder=embedder,
        observed_at="2026-01-01T00:00:00+00:00",
    )
    write_memory(
        store,
        kind="fact",
        attribute="residence",
        value="深圳",
        embedder=embedder,
        observed_at="2026-02-01T00:00:00+00:00",
    )
    write_memory(
        store,
        kind="fact",
        attribute="book_preference",
        value="科幻",
        embedder=embedder,
        observed_at="2026-03-01T00:00:00+00:00",
    )

    found = search_memory(store, "饮品禁忌", embedder=embedder)
    assert found.index("深圳") < found.index("戒掉咖啡")
    assert "科幻" not in found
    store.close()


def test_retired_fact_stays_out_of_the_vector_pool_until_history_is_requested(tmp_path):
    store = Store(tmp_path / "memory.db")
    embedder = MapEmbedder(
        {
            "residence 上海": _axis(0),
            "residence 杭州": _axis(1),
            "以前的城市": _axis(0),
        }
    )
    write_memory(
        store,
        kind="fact",
        attribute="residence",
        value="上海",
        embedder=embedder,
        observed_at="2026-01-01T00:00:00+00:00",
    )
    write_memory(
        store,
        kind="fact",
        attribute="residence",
        value="杭州",
        embedder=embedder,
        observed_at="2026-06-01T00:00:00+00:00",
    )

    current = search_memory(store, "以前的城市", embedder=embedder)
    assert "上海" not in current
    history = search_memory(store, "以前的城市", embedder=embedder, include_history=True)
    assert "上海" in history
    assert "已退役" in history
    store.close()


def test_embedder_failure_keeps_write_and_falls_back_to_keywords(tmp_path):
    store = Store(tmp_path / "memory.db")

    class Down:
        def embed(self, texts: list[str]) -> None:
            return None

    wrote = write_memory(
        store,
        kind="fact",
        attribute="residence",
        value="珠海",
        embedder=Down(),
    )
    assert store.get_vectors(wrote.record.id) == (None, None)
    assert "珠海" in search_memory(store, "珠海", embedder=Down())
    assert "未找到" in search_memory(store, "饮品禁忌", embedder=Down())
    store.close()


def test_search_tool_uses_the_same_embedder(tmp_path):
    store = Store(tmp_path / "memory.db")
    embedder = MapEmbedder(
        {
            "coffee_intake 戒掉咖啡": _axis(0),
            "饮品禁忌": _axis(0),
        }
    )
    write_memory(store, kind="fact", attribute="coffee_intake", value="戒掉咖啡", embedder=embedder)
    tools = {tool.name: tool for tool in make_tools(store, embedder=embedder)}
    text = tools["memory_search"].invoke({"query": "饮品禁忌"})
    assert "戒掉咖啡" in text
    store.close()


def test_old_database_gains_vector_columns(tmp_path):
    path = tmp_path / "memory.db"
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE memory_record (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            subject TEXT NOT NULL,
            attribute TEXT NOT NULL DEFAULT '',
            applies_when TEXT NOT NULL DEFAULT '',
            value TEXT NOT NULL,
            source TEXT NOT NULL,
            origin_text TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            supersede_of TEXT,
            derived_from TEXT,
            consolidated_at TEXT,
            created_at TEXT NOT NULL,
            observed_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    store = Store(path)
    embedder = MapEmbedder({"residence 杭州": _axis(0)})
    wrote = write_memory(store, kind="fact", attribute="residence", value="杭州", embedder=embedder)
    vec_value, vec_origin = store.get_vectors(wrote.record.id)
    assert vec_value is not None
    assert vec_origin is None
    store.close()


def test_dashscope_request_matches_compatible_embeddings_api():
    seen: dict = {}

    def opener(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        seen["body"] = json.loads(request.data.decode("utf-8"))
        seen["timeout"] = timeout
        return _Response(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 2.0]},
                    {"index": 0, "embedding": [3.0, 0.0]},
                ]
            }
        )

    client = DashScopeEmbedder(
        api_key="sk-test",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/",
        opener=opener,
    )
    vectors = client.embed(["鸭梨", "香蕉"])
    assert vectors == [[3.0, 0.0], [0.0, 2.0]]
    assert seen["url"] == "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["timeout"] == 8.0
    assert seen["body"] == {
        "model": "text-embedding-v4",
        "input": ["鸭梨", "香蕉"],
        "dimensions": 768,
        "encoding_format": "float",
    }


def test_dashscope_timeout_returns_none():
    def opener(request, timeout):
        raise TimeoutError("slow")

    client = DashScopeEmbedder(api_key="sk-test", base_url="https://example.com/v1", opener=opener)
    assert client.embed(["鸭梨"]) is None

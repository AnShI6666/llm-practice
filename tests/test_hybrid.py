"""HybridRetriever 的单元测试。"""
import pytest

from core.models import Chunk
from core.retrieval import HybridRetriever


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="d1",
        text=text,
        start_char=0,
        end_char=len(text),
        char_count=len(text),
        token_estimate=max(1, len(text) // 2),
    )


class _FakeRetriever:
    """记录调用参数，并返回固定结果的假检索器。"""

    def __init__(self, results: list[tuple[Chunk, float]]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


def test_hybrid_uses_rrf_and_returns_chunks() -> None:
    c1 = _make_chunk("c1", "Cat5e 线缆")
    c2 = _make_chunk("c2", "94 Mbps 测速")
    c3 = _make_chunk("c3", "手冲咖啡")

    dense = _FakeRetriever([(c1, 0.9), (c2, 0.8)])
    sparse = _FakeRetriever([(c2, 10.0), (c3, 9.0)])
    hybrid = HybridRetriever(
        dense,
        sparse,
        dense_top_k=2,
        sparse_top_k=2,
        rrf_k=60,
    )

    results = hybrid.retrieve("测试问题", top_k=2)

    # c2 在两路都排第 2，RRF 分数高于只在 dense 排第 1 的 c1。
    assert [chunk.chunk_id for chunk, _ in results] == ["c2", "c1"]
    assert all(isinstance(chunk, Chunk) for chunk, _ in results)
    assert dense.calls == [("测试问题", 2)]
    assert sparse.calls == [("测试问题", 2)]


def test_hybrid_top_k_zero_does_not_call_retrievers() -> None:
    dense = _FakeRetriever([])
    sparse = _FakeRetriever([])
    hybrid = HybridRetriever(dense, sparse)

    assert hybrid.retrieve("测试问题", top_k=0) == []
    assert dense.calls == []
    assert sparse.calls == []


def test_hybrid_tie_break_by_chunk_id() -> None:
    c1 = _make_chunk("c1", "a")
    c2 = _make_chunk("c2", "b")
    dense = _FakeRetriever([(c2, 1.0)])
    sparse = _FakeRetriever([(c1, 1.0)])
    hybrid = HybridRetriever(dense, sparse)

    results = hybrid.retrieve("测试问题", top_k=2)

    assert [chunk.chunk_id for chunk, _ in results] == ["c1", "c2"]


def test_hybrid_rejects_invalid_top_k_settings() -> None:
    dense = _FakeRetriever([])
    sparse = _FakeRetriever([])

    with pytest.raises(ValueError):
        HybridRetriever(dense, sparse, dense_top_k=0)
    with pytest.raises(ValueError):
        HybridRetriever(dense, sparse, sparse_top_k=0)
    with pytest.raises(ValueError):
        HybridRetriever(dense, sparse, rrf_k=-1)

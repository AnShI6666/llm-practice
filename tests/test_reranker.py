from core.models import Chunk
from core.reranker import RerankRetriever


def _chunk(cid: str, text: str = "x") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="d1",
        text=text,
        start_char=0,
        end_char=len(text),
        char_count=len(text),
        token_estimate=max(1, len(text) // 2),
    )


class _FakeBase:
    def __init__(self, results: list[tuple[Chunk, float]]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 5):
        self.calls.append((query, top_k))
        return self.results[:top_k]


class _FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(self, query, candidates, top_k=5):
        self.calls.append((query, len(candidates), top_k))
        return candidates[:top_k]


def test_rerank_retriever_recalls_20_then_returns_top_k() -> None:
    base = _FakeBase([(_chunk(f"c{i}"), 1.0) for i in range(20)])
    reranker = _FakeReranker()
    retriever = RerankRetriever(base, reranker, recall_k=20, top_k=5)

    result = retriever.retrieve("q", top_k=3)

    assert base.calls == [("q", 20)]
    assert reranker.calls == [("q", 20, 3)]
    assert len(result) == 3


def test_rerank_retriever_rejects_recall_k_smaller_than_top_k() -> None:
    import pytest

    with pytest.raises(ValueError):
        RerankRetriever(_FakeBase([]), _FakeReranker(), recall_k=3, top_k=5)
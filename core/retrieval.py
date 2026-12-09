"""检索模块：稠密检索、BM25 与 RRF 混合检索。"""
from typing import Protocol

from core.bm25 import BM25Index
from core.embedding import EmbeddingClient
from core.models import Chunk
from core.vector_store import VectorStore


class RetrieverLike(Protocol):
    """所有检索器对外的统一接口。"""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        ...


class Retriever:
    """稠密检索：Embedding + 向量库。"""

    def __init__(self, embed_client: EmbeddingClient, vector_store: VectorStore):
        self.embed_client = embed_client
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """对外接口：输入字符串问题，返回最相似的 K 个块。"""
        # 1. 把问题变成向量
        query_vector = self.embed_client.embed(query)
        # 2. 去向量库搜
        return self.vector_store.search(query_vector, top_k=top_k)


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """倒数排名融合（Reciprocal Rank Fusion）。

    公式：
        score(d) = Σ 1 / (k + rank_i(d))

    rank 从 1 开始。一个文档同时出现在多个列表里时，分数相加。
    """
    if k < 0:
        raise ValueError("k 不能为负数")

    fused: dict[str, float] = {}

    for ranking in rankings:
        # 同一个列表里如果重复出现同一个 id，只算第一次，避免重复加分。
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return fused


class BM25Retriever:
    """把 BM25Index 包装成和 Retriever 一样的 retrieve 接口。"""

    def __init__(self, index: BM25Index) -> None:
        self._index = index

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        return self._index.search(query, top_k=top_k)


class HybridRetriever:
    """稠密 + 稀疏双路召回，再用 RRF 融合。"""

    def __init__(
        self,
        dense: RetrieverLike,
        sparse: RetrieverLike,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        if dense_top_k <= 0:
            raise ValueError("dense_top_k 必须大于 0")
        if sparse_top_k <= 0:
            raise ValueError("sparse_top_k 必须大于 0")
        if rrf_k < 0:
            raise ValueError("rrf_k 不能为负数")

        self._dense = dense
        self._sparse = sparse
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            return []

        dense_results = self._dense.retrieve(query, top_k=self._dense_top_k)
        sparse_results = self._sparse.retrieve(query, top_k=self._sparse_top_k)

        rankings = [
            [chunk.chunk_id for chunk, _ in dense_results],
            [chunk.chunk_id for chunk, _ in sparse_results],
        ]
        fused = rrf_fuse(rankings, k=self._rrf_k)

        # 两路结果里可能都有同一个 chunk，保留任意一个 Chunk 对象即可。
        chunks: dict[str, Chunk] = {}
        for chunk, _ in [*dense_results, *sparse_results]:
            chunks.setdefault(chunk.chunk_id, chunk)

        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        return [
            (chunks[chunk_id], score)
            for chunk_id, score in ordered[:top_k]
            if chunk_id in chunks
        ]

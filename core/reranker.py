"""Rerank 包装器：先多召回，再用 cross-encoder/rerank API 精排。"""
from __future__ import annotations

import logging
import time
from typing import Any, Protocol

import httpx

from core.models import Chunk
from core.retrieval import RetrieverLike

logger = logging.getLogger(__name__)


class RerankError(Exception):
    """Rerank 调用或响应校验失败。"""


class Reranker(Protocol):
    """精排器接口。"""

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        ...


class ZhipuReranker:
    """智谱 rerank API 封装。"""

    def __init__(
        self,
        api_key: str,
        model: str = "rerank",
        base_url: str = "https://open.bigmodel.cn/api/paas/v4",
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("api_key 不能为空")
        self._api_key = api_key
        self.model = model
        self._base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        if top_k <= 0 or not candidates:
            return []

        url = f"{self._base_url}/rerank"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "query": query,
            "documents": [chunk.text for chunk, _ in candidates],
        }

        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.perf_counter()
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload, headers=headers)
                elapsed_ms = (time.perf_counter() - start) * 1000

                # 4xx 不重试；401/403 给明确提示
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    self._raise_for_http_error(resp)

                # 429 / 5xx 可重试
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    last_error = RerankError(
                        f"HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                    wait = 2 ** (attempt - 1)
                    logger.warning(
                        "Rerank 第 %d/%d 次失败（HTTP %d），%d 秒后重试",
                        attempt, self.max_retries, resp.status_code, wait,
                    )
                    if attempt < self.max_retries:
                        time.sleep(wait)
                    continue

                data: Any = resp.json()
                raw_results = data.get("results")
                scores = self._parse_scores(raw_results, len(candidates))

                order = sorted(
                    range(len(candidates)),
                    key=lambda i: (-scores[i], i),
                )
                limit = min(top_k, len(candidates))
                logger.info(
                    "Rerank 成功：%d 个候选 -> %d 个，耗时 %.0f ms",
                    len(candidates), limit, elapsed_ms,
                )
                return [
                    (candidates[i][0], scores[i])
                    for i in order[:limit]
                ]

            except RerankError:
                raise
            except httpx.TimeoutException as exc:
                last_error = exc
                wait = 2 ** (attempt - 1)
                logger.warning(
                    "Rerank 超时（第 %d/%d 次），%d 秒后重试",
                    attempt, self.max_retries, wait,
                )
                if attempt < self.max_retries:
                    time.sleep(wait)
            except httpx.RequestError as exc:
                last_error = exc
                logger.warning(
                    "Rerank 网络错误（第 %d/%d 次）：%s",
                    attempt, self.max_retries, exc,
                )
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt - 1))

        raise RerankError(
            f"Rerank 失败，已重试 {self.max_retries} 次：{last_error}"
        ) from last_error

    @staticmethod
    def _parse_scores(raw: Any, expected: int) -> list[float]:
        """把 API 的 results 转成按原始 index 对齐的分数表。"""
        if not isinstance(raw, list):
            raise RerankError("Rerank 响应缺少 results 列表")
        if len(raw) != expected:
            raise RerankError(
                f"Rerank 返回数量不符：期望 {expected}，实际 {len(raw)}"
            )

        scores = [0.0] * expected
        seen: set[int] = set()

        for item in raw:
            if not isinstance(item, dict):
                raise RerankError("Rerank results 中存在非对象项")
            index = item.get("index")
            score = item.get("relevance_score")
            if not isinstance(index, int) or not 0 <= index < expected:
                raise RerankError(f"Rerank 返回了非法 index：{index!r}")
            if index in seen:
                raise RerankError(f"Rerank 返回了重复 index：{index}")
            if not isinstance(score, (int, float)):
                raise RerankError(
                    f"Rerank index={index} 的 relevance_score 非法：{score!r}"
                )
            seen.add(index)
            scores[index] = float(score)

        return scores

    @staticmethod
    def _raise_for_http_error(resp: httpx.Response) -> None:
        detail = resp.text[:300]
        if resp.status_code in (401, 403):
            msg = (
                f"Rerank 认证失败（{resp.status_code}）："
                f"请检查智谱 API Key 是否有 rerank 权限。{detail}"
            )
        elif resp.status_code == 404:
            msg = f"Rerank 端点不存在（404）：{detail}"
        elif resp.status_code == 400:
            msg = f"Rerank 请求参数非法（400）：{detail}"
        else:
            msg = f"Rerank 请求失败（HTTP {resp.status_code}）：{detail}"
        raise RerankError(msg)


class RerankRetriever:
    """在任意 Retriever 之上加一层精排。

    设计成包装器，保证可以做消融：
        dense -> HybridRetriever(dense, bm25) -> RerankRetriever(...)
    """

    def __init__(
        self,
        base: RetrieverLike,
        reranker: Reranker,
        recall_k: int = 20,
        top_k: int = 5,
    ) -> None:
        if recall_k <= 0:
            raise ValueError("recall_k 必须大于 0")
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if recall_k < top_k:
            raise ValueError("recall_k 不能小于 top_k")

        self._base = base
        self._reranker = reranker
        self._recall_k = recall_k
        self._top_k = top_k
        self.total_rerank_ms: float = 0.0
        self.rerank_calls: int = 0
        self.last_rerank_ms: float = 0.0

    def retrieve(
            self,
            query: str,
            top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        candidates = self._base.retrieve(query, top_k=self._recall_k)
        limit = min(top_k, self._top_k, len(candidates))
        if limit <= 0:
            return []

        start = time.perf_counter()
        results = self._reranker.rerank(query, candidates, top_k=limit)
        elapsed_ms = (time.perf_counter() - start) * 1000

        self.last_rerank_ms = elapsed_ms
        self.total_rerank_ms += elapsed_ms
        self.rerank_calls += 1
        return results

    @property
    def avg_rerank_ms(self) -> float:
        if self.rerank_calls == 0:
            return 0.0
        return self.total_rerank_ms / self.rerank_calls
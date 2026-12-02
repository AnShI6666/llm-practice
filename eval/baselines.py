"""三组 baseline：B0 纯模型、B1 朴素 RAG、B2 完整系统。

三组都实现同一个 Answerer 接口，返回同一种 RagAnswer，
这样 run_eval.py 不需要为每组写不同的处理逻辑。
"""
from __future__ import annotations

import time
from typing import Protocol

from core.generator import judge_abstained
from core.models import Chunk, RagAnswer
from core.prompts import build_context_block


B0_SYSTEM = """你是一个知识助手。请尽量准确、简洁地回答用户的问题。
如果你不确定，请明确说明不确定，不要编造。"""

B1_SYSTEM = """你是一个知识助手。请根据用户提供的资料回答问题。
要求：准确、简洁；只使用资料中的信息，不要编造。"""


class ChatClient(Protocol):
    """B0/B1 只需要“问一句、拿回答和 token 数”的能力。"""

    def ask_with_usage(
        self, question: str, system: str | None = None
    ) -> tuple[str, int, int]: ...


class RetrieverLike(Protocol):
    """B1 只需要 retrieve 这一个方法，方便测试时替换成假对象。"""

    def retrieve(
        self, query: str, top_k: int = 5
    ) -> list[tuple[Chunk, float]]: ...


class Answerer(Protocol):
    """统一的回答接口。三组 baseline 和正式系统都实现它。"""

    def answer(self, question: str) -> RagAnswer: ...


def _timed_ask(
    client: ChatClient,
    question: str,
    system: str,
) -> tuple[str, int, int, int]:
    """调用 LLM，并只统计“生成段”的耗时。

    这样 B0/B1/B2 的 latency_ms 口径一致：
    B2 的 Generator 也只统计 LLM 调用，不统计检索。
    """
    t0 = time.perf_counter()
    raw, prompt_tokens, completion_tokens = client.ask_with_usage(
        question, system=system
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return raw, prompt_tokens, completion_tokens, latency_ms


class NoRetrievalAnswerer:
    """B0：纯模型，不检索。

    输入只有问题，没有任何资料。
    abstained 只记录模型“自发拒答”，不是我们要求它拒答。
    """

    def __init__(self, llm: ChatClient) -> None:
        self._llm = llm

    def answer(self, question: str) -> RagAnswer:
        raw, prompt_tokens, completion_tokens, latency_ms = _timed_ask(
            self._llm, question, B0_SYSTEM
        )
        return RagAnswer(
            question=question,
            answer=raw,
            citations=[],
            abstained=judge_abstained(raw),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


def build_naive_prompt(question: str, chunks: list[Chunk]) -> str:
    """B1 的 prompt：给资料，但不要求编号引用，也不要求拒答。"""
    context = (
        build_context_block(chunks)
        if chunks
        else "（没有检索到资料）"
    )
    return f"""请根据下面的资料回答问题。

{context}

问题：{question}"""


class NaiveRagAnswerer:
    """B1：朴素 RAG。

    刻意保持“朴素”：
    - 不做上下文裁剪（固定 top-3 全塞）
    - 不要求引用
    - 不要求拒答
    - 用同一份索引，保证检索环节不是变量
    """

    def __init__(
        self,
        retriever: RetrieverLike,
        llm: ChatClient,
        top_k: int = 3,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k 必须 >= 1")
        self._retriever = retriever
        self._llm = llm
        self._top_k = top_k

    def answer(self, question: str) -> RagAnswer:
        candidates = self._retriever.retrieve(question, top_k=self._top_k)
        chunks = [chunk for chunk, _score in candidates]

        raw, prompt_tokens, completion_tokens, latency_ms = _timed_ask(
            self._llm,
            build_naive_prompt(question, chunks),
            B1_SYSTEM,
        )

        return RagAnswer(
            question=question,
            answer=raw,
            citations=[],  # B1 不解析 [n]，也不提供引用
            abstained=judge_abstained(raw),  # 只记录模型自发拒答
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


class FullRagAnswerer:
    """B2：完整系统。

    不重新实现检索/裁剪/引用/拒答，只把 RAGPipeline 适配成 Answerer。
    这样 B2 就是正式系统本身，不会出现“评测版和线上版不一致”。
    """

    def __init__(self, pipeline: Answerer) -> None:
        self._pipeline = pipeline

    def answer(self, question: str) -> RagAnswer:
        return self._pipeline.answer(question)
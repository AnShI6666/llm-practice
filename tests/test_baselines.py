import pytest

from core.models import Chunk, RagAnswer
from eval.baselines import (
    B1_SYSTEM,
    FullRagAnswerer,
    NaiveRagAnswerer,
    NoRetrievalAnswerer,
)


class FakeChat:
    def __init__(
        self,
        raw: str = "这是一个回答。",
        prompt_tokens: int = 10,
        completion_tokens: int = 5,
    ) -> None:
        self.raw = raw
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[tuple[str, str | None]] = []

    def ask_with_usage(
        self, question: str, system: str | None = None
    ) -> tuple[str, int, int]:
        self.calls.append((question, system))
        return self.raw, self.prompt_tokens, self.completion_tokens


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int]] = []

    def retrieve(
        self, query: str, top_k: int = 5
    ) -> list[tuple[Chunk, float]]:
        self.calls.append((query, top_k))
        return [(chunk, 1.0) for chunk in self.chunks[:top_k]]


class FakePipeline:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def answer(self, question: str) -> RagAnswer:
        self.questions.append(question)
        return RagAnswer(question=question, answer="B2 的回答")


def make_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"d_{i:04d}",
        doc_id="d",
        text=f"资料内容{i}",
        start_char=i * 100,
        end_char=i * 100 + 10,
        char_count=10,
        token_estimate=5,
    )


def test_b0_uses_serious_prompt_and_has_no_citations() -> None:
    chat = FakeChat("巴黎是法国首都。")
    result = NoRetrievalAnswerer(chat).answer("法国首都是哪？")

    assert result.citations == []
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert len(chat.calls) == 1
    assert "不确定" in (chat.calls[0][1] or "")


def test_b0_records_spontaneous_refusal() -> None:
    chat = FakeChat("未找到相关内容。缺少：可靠资料。")
    result = NoRetrievalAnswerer(chat).answer("一个没有资料的问题")
    assert result.abstained is True


def test_b1_retrieves_top3_and_stuffs_all_three() -> None:
    chat = FakeChat("答案 [1]")
    retriever = FakeRetriever([make_chunk(i) for i in range(4)])

    result = NaiveRagAnswerer(retriever, chat, top_k=3).answer("问题")

    assert retriever.calls == [("问题", 3)]
    prompt = chat.calls[0][0]
    assert "资料内容0" in prompt
    assert "资料内容1" in prompt
    assert "资料内容2" in prompt
    assert "资料内容3" not in prompt
    # B1 不解析引用，即使模型自己写了 [1]
    assert result.citations == []


def test_b1_calls_llm_even_when_no_chunks() -> None:
    chat = FakeChat("没有资料我也硬答。")
    retriever = FakeRetriever([])

    result = NaiveRagAnswerer(retriever, chat).answer("问题")

    assert result.answer == "没有资料我也硬答。"
    assert len(chat.calls) == 1
    assert "没有检索到资料" in chat.calls[0][0]


def test_b1_system_prompt_does_not_require_citations() -> None:
    assert "标注" not in B1_SYSTEM
    assert "[1]" not in B1_SYSTEM


def test_b2_delegates_to_pipeline() -> None:
    pipeline = FakePipeline()
    result = FullRagAnswerer(pipeline).answer("问题")

    assert result.answer == "B2 的回答"
    assert pipeline.questions == ["问题"]


def test_b2_preserves_pipeline_result() -> None:
    pipeline = FakePipeline()
    result = FullRagAnswerer(pipeline).answer("问题")
    assert result.question == "问题"


def test_naive_rejects_nonpositive_top_k() -> None:
    with pytest.raises(ValueError):
        NaiveRagAnswerer(FakeRetriever([]), FakeChat(), top_k=0)
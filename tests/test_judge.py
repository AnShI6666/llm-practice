"""测试 LLM-as-judge 的解析、重试和固定模型。"""
import pytest

from eval.judge import (
    Judge,
    JudgeError,
    build_correctness_prompt,
    build_judge,
    parse_judge_result,
)


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def ask(self, question, system=None):
        self.calls.append((question, system))
        return self.replies.pop(0)


def test_parse_plain_json():
    result = parse_judge_result('{"verdict": "correct", "reason": "全对"}')
    assert result.verdict == "correct"
    assert result.reason == "全对"


def test_parse_markdown_fence():
    raw = '```json\n{"verdict": "partial", "reason": "少一个条件"}\n```'
    result = parse_judge_result(raw)
    assert result.verdict == "partial"


def test_parse_invalid_verdict_raises():
    with pytest.raises(ValueError):
        parse_judge_result('{"verdict": "maybe", "reason": "?"}')


def test_judge_retries_then_succeeds():
    client = FakeClient([
        "不是 JSON",
        '{"verdict": "partial", "reason": "少一点"}',
    ])
    judge = Judge(client)

    result = judge.judge_correctness("问题", "标准答案", "回答")

    assert result.verdict == "partial"
    assert len(client.calls) == 2


def test_judge_raises_after_all_invalid():
    client = FakeClient(["坏", "还是坏", "仍然坏"])
    judge = Judge(client)

    with pytest.raises(JudgeError):
        judge.judge_correctness("问题", "标准答案", "回答")

    assert len(client.calls) == 3


def test_judge_rejects_empty_gold_answer():
    client = FakeClient([])
    judge = Judge(client)

    with pytest.raises(ValueError):
        judge.judge_correctness("问题", "  ", "回答")

    assert client.calls == []


def test_prompt_contains_fields_and_rules():
    prompt = build_correctness_prompt("问题A", "答案B", "回答C")

    assert "问题A" in prompt
    assert "答案B" in prompt
    assert "回答C" in prompt
    assert "只依据" in prompt
    assert "啰嗦" in prompt


def test_build_judge_uses_fixed_model(monkeypatch):
    captured = {}

    class FakeLLMClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeConfig:
        api_key = "sk-test"
        base_url = "https://api.deepseek.com"
        timeout = 30.0
        max_retries = 4

    monkeypatch.setattr("eval.judge.LLMClient", FakeLLMClient)
    monkeypatch.setattr("eval.judge.load_config", lambda: FakeConfig())

    build_judge()

    assert captured["model"] == "deepseek-chat"
    assert captured["temperature"] == 0.0
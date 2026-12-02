"""LLM-as-judge：判定答案正确性。

设计原则：
1. judge 用固定模型，不随生成模型变；
2. 评分标准写死在 prompt 里，不给模型自由发挥；
3. 输出强制 JSON，字段固定；
4. 解析失败重试，连续失败抛 JudgeError，不返回默认值。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from core.config import load_config
from core.llm_client import LLMClient

logger = logging.getLogger(__name__)

JUDGE_MODEL = "deepseek-chat"
JUDGE_TEMPERATURE = 0.0
MAX_JUDGE_ATTEMPTS = 3

Verdict = Literal["correct", "partial", "wrong", "refused"]
VALID_VERDICTS: frozenset[str] = frozenset(
    {"correct", "partial", "wrong", "refused"}
)


class JudgeError(Exception):
    """judge 连续失败时抛出。"""


@dataclass(frozen=True)
class JudgeResult:
    verdict: Verdict
    reason: str


class JudgeClient(Protocol):
    """只依赖 ask()，测试时可以注入假客户端。"""

    def ask(self, question: str, system: str | None = None) -> str: ...


CORRECTNESS_SYSTEM = (
    "你是严格的事实核查员。你只依据【标准答案】判断【回答】是否正确，"
    "不使用你自己的知识。"
)

CORRECTNESS_PROMPT = """【问题】
{question}

【标准答案】
{gold_answer}

【回答】
{answer}

判定标准：
- correct：关键事实全部正确，且回答了问题
- partial：部分关键事实正确，但有不完整或有小错
- wrong：关键事实错误，或答非所问
- refused：以“未找到”等形式拒答

要求：
1. 只依据【标准答案】判断，不要用你自己的知识。
2. 回答更啰嗦不代表更正确；简洁不扣分，啰嗦不加分。
3. 数字、条件、否定关系错误一律判 wrong。
4. 如果【标准答案】在纠正一个错误前提，回答必须指出前提错误并给出正确说法；
   只拒答记 refused，顺着错误前提说记 wrong。
5. 回答中的 [n] 引用编号不影响正确性判断。
6. 只输出 JSON：{{"verdict": "...", "reason": "不超过40字"}}
"""


def build_correctness_prompt(question: str, gold_answer: str, answer: str) -> str:
    """拼 prompt。gold_answer 为空时直接报错，不调模型。"""
    if not gold_answer.strip():
        raise ValueError("gold_answer 为空，不能判分")
    return CORRECTNESS_PROMPT.format(
        question=question,
        gold_answer=gold_answer,
        answer=answer,
    )


def parse_judge_result(raw: str) -> JudgeResult:
    """把模型输出解析成 JudgeResult。

    兼容三种情况：
    - 纯 JSON
    - ```json ... ``` 代码块
    - JSON 前后有少量解释文字
    """
    text = raw.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"没有找到 JSON：{raw[:120]}")

    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("judge JSON 顶层必须是对象")

    verdict = data.get("verdict")
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"非法 verdict：{verdict!r}")

    reason = str(data.get("reason", "")).strip()
    return JudgeResult(verdict=cast(Verdict, verdict), reason=reason)


class Judge:
    def __init__(self, client: JudgeClient) -> None:
        self._client = client

    def judge_correctness(
        self, question: str, gold_answer: str, answer: str
    ) -> JudgeResult:
        prompt = build_correctness_prompt(question, gold_answer, answer)
        current_prompt = prompt
        last_raw = ""

        for attempt in range(1, MAX_JUDGE_ATTEMPTS + 1):
            raw = self._client.ask(current_prompt, system=CORRECTNESS_SYSTEM)
            last_raw = raw

            try:
                return parse_judge_result(raw)
            except ValueError as exc:
                logger.warning(
                    "judge 第 %d/%d 次输出非法：%s",
                    attempt,
                    MAX_JUDGE_ATTEMPTS,
                    exc,
                )
                current_prompt = (
                    prompt
                    + "\n\n注意：上一次输出不是合法 JSON。"
                    "请只输出一个 JSON 对象，不要 markdown，不要解释。"
                )

        raise JudgeError(
            f"judge 连续 {MAX_JUDGE_ATTEMPTS} 次输出非法，"
            f"最后输出：{last_raw[:200]}"
        )


def build_judge() -> Judge:
    """生产环境入口：固定 judge 模型和 temperature。"""
    cfg = load_config()
    client = LLMClient(
        api_key=cfg.api_key,
        model=JUDGE_MODEL,
        base_url=cfg.base_url,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
        temperature=JUDGE_TEMPERATURE,
    )
    return Judge(client)
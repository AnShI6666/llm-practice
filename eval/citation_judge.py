"""LLM-as-judge：判断引用原文是否支持答案中的陈述。

设计原则：
1. 只判断“引用是否支持陈述”，不判断答案是否符合 gold_answer；
2. judge 固定模型和 temperature；
3. 输出强制 JSON：{"supported": bool, "reason": str}；
4. 解析失败重试，连续失败抛 CitationJudgeError。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from core.config import load_config
from core.llm_client import LLMClient
from core.models import Citation, RagAnswer
from eval.judge import (
    JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    MAX_JUDGE_ATTEMPTS,
    JudgeClient,
)

logger = logging.getLogger(__name__)


class CitationJudgeError(Exception):
    """citation judge 连续失败时抛出。"""


@dataclass(frozen=True)
class CitationJudgment:
    marker: int
    statement: str
    supported: bool
    reason: str


CITATION_SYSTEM = (
    "你是严格的引用核查员。你只判断【引用原文】中是否有内容支持【陈述】，"
    "不使用你自己的知识补充引用原文没有的信息。"
)

CITATION_PROMPT = """【陈述】
{statement}

【引用原文】
{quote}

判定标准：
- supported=true：引用原文中确实有支持该陈述的内容；允许同义改写，
  不要求逐字一致。
- supported=false：引用原文没有相关内容、只沾边、只重复关键词，或与陈述矛盾。
- 引用原文可能很长；只要其中有一句能支持陈述，就判 true。
- 不要用你自己的知识补充引用原文没有的信息。

只输出 JSON：{{"supported": true, "reason": "不超过40字"}}
"""

_SENTENCE_ENDS = "。！？!?\n"


def extract_statement(answer: str, marker: int) -> str:
    """取 [marker] 前面最近的一句话。

    找不到编号或前面没有文字时返回空串；调用方会将空串判为不支持。
    """
    token = f"[{marker}]"
    pos = answer.find(token)
    if pos < 0:
        return ""

    before = answer[:pos]
    cut = max(
        (before.rfind(ch) for ch in _SENTENCE_ENDS),
        default=-1,
    )
    statement = before[cut + 1:] if cut >= 0 else before
    statement = re.sub(r"\[\d+\]", "", statement)
    return statement.strip()


def build_citation_prompt(statement: str, quote: str) -> str:
    return CITATION_PROMPT.format(
        statement=statement,
        quote=quote,
    )


def parse_citation_result(raw: str) -> tuple[bool, str]:
    """解析 {"supported": bool, "reason": str}。

    兼容纯 JSON、```json 代码块、JSON 前后有解释文字。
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
        raise ValueError("citation judge JSON 顶层必须是对象")

    supported = data.get("supported")
    if not isinstance(supported, bool):
        raise ValueError(f"supported 必须是布尔值：{supported!r}")

    reason = str(data.get("reason", "")).strip()
    return supported, reason


class CitationJudge:
    def __init__(self, client: JudgeClient) -> None:
        self._client = client

    def judge_citation(
        self,
        citation: Citation,
        statement: str,
    ) -> CitationJudgment:
        if not statement.strip():
            return CitationJudgment(
                marker=citation.marker,
                statement=statement,
                supported=False,
                reason="找不到对应陈述",
            )

        if not citation.quote.strip():
            return CitationJudgment(
                marker=citation.marker,
                statement=statement,
                supported=False,
                reason="引用原文为空",
            )

        prompt = build_citation_prompt(statement, citation.quote)
        current_prompt = prompt
        last_raw = ""

        for attempt in range(1, MAX_JUDGE_ATTEMPTS + 1):
            raw = self._client.ask(
                current_prompt,
                system=CITATION_SYSTEM,
            )
            last_raw = raw

            try:
                supported, reason = parse_citation_result(raw)
                return CitationJudgment(
                    marker=citation.marker,
                    statement=statement,
                    supported=supported,
                    reason=reason,
                )
            except ValueError as exc:
                logger.warning(
                    "citation judge 第 %d/%d 次输出非法：%s",
                    attempt,
                    MAX_JUDGE_ATTEMPTS,
                    exc,
                )
                current_prompt = (
                    prompt
                    + "\n\n注意：上一次输出不是合法 JSON。"
                    "请只输出一个 JSON 对象，不要 markdown，不要解释。"
                )

        raise CitationJudgeError(
            f"citation judge 连续 {MAX_JUDGE_ATTEMPTS} 次输出非法，"
            f"最后输出：{last_raw[:200]}"
        )

    def judge_answer(self, answer: RagAnswer) -> list[CitationJudgment]:
        """对一条 RagAnswer 的所有 Citation 逐条判定。"""
        judgments: list[CitationJudgment] = []

        for citation in answer.citations:
            statement = extract_statement(
                answer.answer,
                citation.marker,
            )
            judgments.append(
                self.judge_citation(citation, statement)
            )

        return judgments


def citation_precision(
    judgments: list[CitationJudgment],
) -> float | None:
    """被支持引用数 / 总引用数；没有引用返回 None。"""
    if not judgments:
        return None
    return sum(1 for j in judgments if j.supported) / len(judgments)


def build_citation_judge() -> CitationJudge:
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
    return CitationJudge(client)
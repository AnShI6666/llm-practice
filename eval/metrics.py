"""把 run_eval 的逐条记录汇总成 v1 指标。

设计原则：
1. 分母写死，不因为某条 judge 失败就偷偷缩小分母；
2. 没有数据的指标返回 None，不返回 0；
3. 检索指标只对“有 gold_spans 的样本”计算；
4. M2 引用准确率需要 citation judge，当前先留 None，不伪造 0。
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from core.models import Chunk


def is_gold_hit(chunk: Chunk, sample: dict[str, Any]) -> bool:
    """判断一个块是否命中该样本的任一 gold_span。

    规则：
    - doc_id 必须相同；
    - 字符区间按半开区间 [start, end) 判交集：
      chunk.start < span.end 且 chunk.end > span.start。
    """
    if chunk.doc_id != sample.get("gold_doc"):
        return False

    for span in sample.get("gold_spans", []):
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            continue
        start, end = int(span[0]), int(span[1])
        if chunk.start_char < end and chunk.end_char > start:
            return True
    return False


def first_gold_rank(
    sample: dict[str, Any],
    candidates: list[tuple[Chunk, float]],
    top_k: int = 5,
) -> int | None:
    """返回第一个命中 gold_span 的排名（从 1 开始）；没命中返回 None。"""
    for rank, (chunk, _score) in enumerate(candidates[:top_k], start=1):
        if is_gold_hit(chunk, sample):
            return rank
    return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _answer(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("answer")
    return value if isinstance(value, dict) else {}


def _retrieval(record: dict[str, Any]) -> dict[str, Any] | None:
    value = record.get("retrieval")
    return value if isinstance(value, dict) else None


def _verdict(record: dict[str, Any]) -> str | None:
    judge = record.get("judge")
    if not isinstance(judge, dict):
        return None
    verdict = judge.get("verdict")
    return verdict if isinstance(verdict, str) else None


def _abstained(record: dict[str, Any]) -> bool:
    return bool(_answer(record).get("abstained", False))


def _refused(record: dict[str, Any]) -> bool:
    """judge 判 refused，或规则层 answer.abstained 为真。"""
    return _abstained(record) or _verdict(record) == "refused"


def _recall_at_k(items: list[dict[str, Any]], k: int) -> float | None:
    """按 first_gold_rank 计算 Recall@k；rank=None 记为未命中。"""
    values: list[float] = []
    for item in items:
        retrieval = _retrieval(item)
        rank = retrieval.get("rank") if retrieval is not None else None
        values.append(
            1.0
            if isinstance(rank, int) and 1 <= rank <= k
            else 0.0
        )
    return _mean(values)


def compute_group_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """计算一组的全部指标。"""
    answerable = [r for r in records if not bool(r.get("should_abstain"))]
    unanswerable = [r for r in records if bool(r.get("should_abstain"))]

    verdicts: Counter[str] = Counter()
    for record in answerable:
        verdicts[_verdict(record) or "missing"] += 1

    correct_n = verdicts.get("correct", 0)
    judged_n = len(answerable) - verdicts.get("missing", 0)
    success_rate = (
        correct_n / len(answerable) if answerable else None
    )

    abstention_recall = (
        sum(1 for r in unanswerable if _abstained(r)) / len(unanswerable)
        if unanswerable
        else None
    )
    false_abstention_rate = (
        sum(1 for r in answerable if _refused(r)) / len(answerable)
        if answerable
        else None
    )

    span_records = [r for r in records if _retrieval(r) is not None]
    main_records = [
        r for r in span_records
        if r.get("type") in ("fact", "multi_hop")
    ]
    trap_records = [
        r for r in span_records
        if r.get("type") == "trap"
    ]

    def recalls(items: list[dict[str, Any]]) -> list[float]:
        return [
            float(_retrieval(r)["recall"])  # type: ignore[index]
            for r in items
        ]

    def reciprocal_ranks(items: list[dict[str, Any]]) -> list[float]:
        return [
            float(_retrieval(r)["rr"])  # type: ignore[index]
            for r in items
        ]

    citation_count = sum(
        len(_answer(r).get("citations", []))
        for r in records
    )

    judgments: list[dict[str, Any]] = []
    for record in records:
        value = record.get("citation_judgments")
        if isinstance(value, list):
            judgments.extend(
                item for item in value if isinstance(item, dict)
            )

    # 只有“每条 Citation 都判过”时才给 precision，
    # 避免只判了一部分却报一个看起来完整的比例。
    citation_precision = (
        sum(
            1 for item in judgments
            if item.get("supported") is True
        ) / len(judgments)
        if judgments and len(judgments) == citation_count
        else None
    )
    invalid_marker_rate = (
        sum(1 for r in records if _answer(r).get("invalid_markers"))
        / len(records)
        if records
        else None
    )

    return {
        "n": len(records),
        "answerable_n": len(answerable),
        "unanswerable_n": len(unanswerable),
        "judged_n": judged_n,
        "judge_errors": sum(1 for r in answerable if r.get("judge_error")),
        "verdict_counts": dict(verdicts),
        "success_rate": success_rate,
        "correct_n": correct_n,
        "abstention_recall": abstention_recall,
        "false_abstention_rate": false_abstention_rate,
        "recall_at_1": _recall_at_k(span_records, 1),
        "recall_at_3": _recall_at_k(span_records, 3),
        "recall_at_5": _mean(recalls(span_records)),
        "mrr": _mean(reciprocal_ranks(span_records)),
        "recall_at_1_main": _recall_at_k(main_records, 1),
        "recall_at_3_main": _recall_at_k(main_records, 3),
        "recall_at_5_main": _mean(recalls(main_records)),
        "mrr_main": _mean(reciprocal_ranks(main_records)),
        "recall_at_5_trap": _mean(recalls(trap_records)),
        "mrr_trap": _mean(reciprocal_ranks(trap_records)),
        # M2 需要 citation judge，Day7 再补；现在不填 0
        "citation_precision":  citation_precision,
        "citation_count": citation_count,
        "citation_judged_n": len(judgments),
        "citation_unjudged_n": citation_count - len(judgments),
        "invalid_marker_rate": invalid_marker_rate,
        "avg_prompt_tokens": _mean([
            float(_answer(r).get("prompt_tokens", 0)) for r in records
        ]),
        "avg_completion_tokens": _mean([
            float(_answer(r).get("completion_tokens", 0)) for r in records
        ]),
        "avg_latency_ms": _mean([
            float(_answer(r).get("latency_ms", 0)) for r in records
        ]),
    }
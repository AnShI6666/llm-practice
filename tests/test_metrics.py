from core.models import Chunk
from eval.metrics import compute_group_metrics, first_gold_rank, is_gold_hit


def make_chunk(start: int, end: int, doc_id: str = "d") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_{start:04d}",
        doc_id=doc_id,
        text="x" * (end - start),
        start_char=start,
        end_char=end,
        char_count=end - start,
        token_estimate=1,
    )


def make_record(
    *,
    type_: str,
    should_abstain: bool,
    abstained: bool = False,
    verdict: str | None = None,
    retrieval: dict[str, float | int | None] | None = None,
    judge_error: str | None = None,
) -> dict:
    return {
        "id": "q-test",
        "type": type_,
        "should_abstain": should_abstain,
        "answer": {
            "answer": "测试回答",
            "abstained": abstained,
            "citations": [],
            "invalid_markers": [],
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "latency_ms": 1000,
        },
        "judge": (
            {"verdict": verdict, "reason": ""}
            if verdict is not None
            else None
        ),
        "judge_error": judge_error,
        "retrieval": retrieval,
    }


def test_gold_hit_uses_half_open_interval() -> None:
    sample = {
        "gold_doc": "d",
        "gold_spans": [[10, 20]],
    }

    assert is_gold_hit(make_chunk(10, 20), sample) is True
    assert is_gold_hit(make_chunk(0, 10), sample) is False  # 右边界不重合
    assert is_gold_hit(make_chunk(20, 30), sample) is False  # 左边界不重合
    assert is_gold_hit(make_chunk(5, 15), sample) is True


def test_gold_hit_rejects_other_doc() -> None:
    sample = {
        "gold_doc": "d",
        "gold_spans": [[10, 20]],
    }
    assert is_gold_hit(make_chunk(10, 20, doc_id="other"), sample) is False


def test_first_gold_rank_returns_one_based_rank() -> None:
    sample = {
        "gold_doc": "d",
        "gold_spans": [[10, 20]],
    }
    candidates = [
        (make_chunk(0, 10), 0.9),
        (make_chunk(10, 20), 0.8),
    ]
    assert first_gold_rank(sample, candidates, top_k=5) == 2


def test_first_gold_rank_returns_none_when_missed() -> None:
    sample = {
        "gold_doc": "d",
        "gold_spans": [[10, 20]],
    }
    candidates = [(make_chunk(20, 30), 0.9)]
    assert first_gold_rank(sample, candidates, top_k=5) is None


def test_compute_group_metrics() -> None:
    records = [
        make_record(
            type_="fact",
            should_abstain=False,
            verdict="correct",
            retrieval={"rank": 1, "recall": 1, "rr": 1.0},
        ),
        make_record(
            type_="fact",
            should_abstain=False,
            verdict="wrong",
            retrieval={"rank": None, "recall": 0, "rr": 0.0},
        ),
        make_record(
            type_="unanswerable",
            should_abstain=True,
            abstained=True,
        ),
        make_record(
            type_="trap",
            should_abstain=False,
            verdict="wrong",
            retrieval={"rank": None, "recall": 0, "rr": 0.0},
        ),
    ]

    metrics = compute_group_metrics(records)

    assert metrics["n"] == 4
    assert metrics["answerable_n"] == 3
    assert metrics["unanswerable_n"] == 1
    assert metrics["success_rate"] == 1 / 3
    assert metrics["abstention_recall"] == 1.0
    assert metrics["false_abstention_rate"] == 0.0
    assert metrics["recall_at_1"] == 1 / 3
    assert metrics["recall_at_3"] == 1 / 3
    assert metrics["recall_at_1_main"] == 0.5
    assert metrics["recall_at_3_main"] == 0.5
    assert metrics["recall_at_5_main"] == 0.5
    assert metrics["recall_at_5_trap"] == 0.0
    assert metrics["mrr"] == 1 / 3


def test_recall_at_1_and_3_use_first_gold_rank() -> None:
    records = [
        make_record(
            type_="fact",
            should_abstain=False,
            verdict="correct",
            retrieval={"rank": 1, "recall": 1, "rr": 1.0},
        ),
        make_record(
            type_="fact",
            should_abstain=False,
            verdict="correct",
            retrieval={"rank": 3, "recall": 1, "rr": 1 / 3},
        ),
        make_record(
            type_="fact",
            should_abstain=False,
            verdict="wrong",
            retrieval={"rank": None, "recall": 0, "rr": 0.0},
        ),
    ]

    metrics = compute_group_metrics(records)

    assert metrics["recall_at_1"] == 1 / 3
    assert metrics["recall_at_3"] == 2 / 3
    assert metrics["recall_at_5"] == 2 / 3
    assert metrics["recall_at_1_main"] == 1 / 3
    assert metrics["recall_at_3_main"] == 2 / 3


def test_missing_judge_does_not_count_as_correct() -> None:
    records = [
        make_record(
            type_="fact",
            should_abstain=False,
            verdict=None,
            judge_error="JudgeError: bad json",
        )
    ]
    metrics = compute_group_metrics(records)

    assert metrics["success_rate"] == 0.0
    assert metrics["judged_n"] == 0
    assert metrics["judge_errors"] == 1
    assert metrics["verdict_counts"]["missing"] == 1


def test_empty_records_returns_none_not_zero() -> None:
    metrics = compute_group_metrics([])

    assert metrics["n"] == 0
    assert metrics["success_rate"] is None
    assert metrics["abstention_recall"] is None
    assert metrics["false_abstention_rate"] is None
    assert metrics["recall_at_5"] is None


def test_false_abstention_counts_judge_refused_even_if_flag_false() -> None:
    records = [
        make_record(
            type_="fact",
            should_abstain=False,
            abstained=False,
            verdict="refused",
        ),
        make_record(
            type_="fact",
            should_abstain=False,
            abstained=True,
            verdict="correct",
        ),
        make_record(
            type_="fact",
            should_abstain=False,
            abstained=False,
            verdict="correct",
        ),
        make_record(
            type_="unanswerable",
            should_abstain=True,
            abstained=True,
        ),
    ]

    metrics = compute_group_metrics(records)

    # 一条 judge refused，一条 answer.abstained=True
    assert metrics["false_abstention_rate"] == 2 / 3
    assert metrics["abstention_recall"] == 1.0
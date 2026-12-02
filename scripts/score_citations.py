"""给已有 B2 结果补 citation judge，不重新生成答案。

用法：
    python scripts/score_citations.py \
        --input data/eval_results/20261201-212121_b2.json \
        --summary data/eval_results/summary.json

先冒烟：
    python scripts/score_citations.py --limit 2
"""
from __future__ import annotations

from typing import Any, cast
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.models import RagAnswer
from eval.citation_judge import build_citation_judge
from eval.judge import JUDGE_MODEL, JUDGE_TEMPERATURE
from eval.metrics import compute_group_metrics


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    return cast(dict[str, Any], data)


def write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/eval_results/20261201-212121_b2.json"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/eval_results/summary.json"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只处理前 N 条有引用的样本，用于冒烟",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="已有 citation_judgments 也重新判",
    )
    args = parser.parse_args()

    data = load(args.input)
    judge = build_citation_judge()

    processed = 0

    for record in data["records"]:
        if args.limit is not None and processed >= args.limit:
            break

        if record.get("citation_judgments") and not args.force:
            continue

        answer_raw = record.get("answer")
        if not isinstance(answer_raw, dict):
            continue

        try:
            answer = RagAnswer.model_validate(answer_raw)
        except Exception as exc:  # noqa: BLE001
            record["citation_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            continue

        if not answer.citations:
            record["citation_judgments"] = []
            continue

        try:
            judgments = judge.judge_answer(answer)
        except Exception as exc:  # noqa: BLE001
            record["citation_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            print(f"{record['id']}: citation judge 失败：{exc}")
            continue

        record["citation_judgments"] = [
            asdict(j) for j in judgments
        ]
        processed += 1
        print(
            f"{record['id']}: {len(judgments)} 条引用，"
            f"支持 {sum(1 for j in judgments if j.supported)} 条"
        )

    data["citation_judge"] = {
        "model": JUDGE_MODEL,
        "temperature": JUDGE_TEMPERATURE,
    }
    data["metrics"] = compute_group_metrics(data["records"])
    write(args.input, data)

    if args.limit is None and args.summary.exists():
        summary = load(args.summary)
        summary.setdefault("groups", {})["b2"] = data["metrics"]
        write(args.summary, summary)
        print(f"已更新：{args.summary}")
    elif args.limit is not None:
        print("limit 模式不更新 summary，避免写入不完整结果。")

    print(
        f"完成 {processed} 条；"
        f"citation_precision = {data['metrics']['citation_precision']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
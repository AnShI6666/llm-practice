"""只补跑评测结果里失败的记录。

用法：
    python scripts/retry_failed.py --groups b1,b2

它会：
1. 找 data/eval_results/ 下最新的 b1/b2 结果；
2. 只挑 error 非空的记录；
3. 重新生成、重新 judge；
4. 合并回原记录，写 *_retry.json 和 summary_retry.json；
5. 不覆盖原始文件。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import load_config
from eval.judge import build_judge
from eval.metrics import compute_group_metrics
from eval.run_eval import (
    build_answerers,
    load_dataset,
    run_group,
    write_json,
)


def find_source(out_dir: Path, group: str) -> Path:
    """找最新的全量结果，排除 _retry 文件。"""
    candidates = [
        p
        for p in out_dir.glob(f"*_{group}.json")
        if not p.stem.endswith("_retry")
    ]
    if not candidates:
        raise FileNotFoundError(f"找不到 {group} 的全量结果")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def needs_retry(record: dict[str, Any]) -> bool:
    """生成失败，或该判没判，都值得补跑。"""
    if record.get("error"):
        return True
    if (
        not record.get("should_abstain")
        and record.get("judge") is None
        and not record.get("judge_error")
    ):
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="补跑失败记录")
    parser.add_argument(
        "--groups",
        default="b1,b2",
        help="要补跑的组，逗号分隔",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval_results"),
        help="全量结果目录",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dataset.jsonl"),
        help="评测集路径",
    )
    args = parser.parse_args()

    groups = [
        item.strip().lower()
        for item in args.groups.split(",")
        if item.strip()
    ]
    if not groups:
        parser.error("至少要选一组")

    try:
        cfg = load_config()
        judge = build_judge()
        dataset = load_dataset(args.dataset)
    except Exception as exc:  # noqa: BLE001
        print(f"初始化失败：{type(exc).__name__}: {exc}")
        return 1

    samples_by_id = {str(s["id"]): s for s in dataset}

    sources: dict[
        str,
        tuple[Path, dict[str, Any], list[dict[str, Any]]],
    ] = {}

    for group in groups:
        try:
            source = find_source(args.out_dir, group)
        except FileNotFoundError as exc:
            print(exc)
            continue

        data = json.loads(source.read_text(encoding="utf-8"))
        failed = [
            record
            for record in data.get("records", [])
            if needs_retry(record)
        ]

        if not failed:
            print(f"{group}: 没有失败记录，跳过")
            continue

        print(f"{group}: {source.name} 发现 {len(failed)} 条失败")
        sources[group] = (source, data, failed)

    if not sources:
        print("没有需要补跑的记录")
        return 0

    try:
        answerers, _ = build_answerers(cfg, list(sources))
    except Exception as exc:  # noqa: BLE001
        print(f"构建回答器失败：{type(exc).__name__}: {exc}")
        return 1

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = args.out_dir / "summary.json"

    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "timestamp": timestamp,
            "model": cfg.model,
            "metrics_version": "v1",
            "dataset": str(args.dataset),
            "groups": {},
        }

    summary["retry_timestamp"] = timestamp

    for group, (source, data, failed) in sources.items():
        selected = []
        for record in failed:
            sample_id = str(record["id"])
            sample = samples_by_id.get(sample_id)
            if sample is None:
                print(f"跳过 {sample_id}：评测集里找不到")
                continue
            selected.append(sample)

        if not selected:
            continue

        # M5 不重算；沿用原来的 retrieval 记录。
        retrieval_cache = {
            str(record["id"]): record.get("retrieval")
            for record in failed
        }

        print(f"\n===== 补跑 {group}：{len(selected)} 条 =====")
        new_records = run_group(
            group=group,
            answerer=answerers[group],
            samples=selected,
            judge=judge,
            retrieval_cache=retrieval_cache,
        )

        by_id = {
            str(record["id"]): record
            for record in data["records"]
        }
        for record in new_records:
            by_id[str(record["id"])] = record

        merged = [
            by_id[str(record["id"])]
            for record in data["records"]
        ]

        metrics = compute_group_metrics(merged)
        out_path = source.with_name(source.stem + "_retry.json")

        write_json(
            out_path,
            {
                **data,
                "n": len(merged),
                "metrics": metrics,
                "retry_timestamp": timestamp,
                "records": merged,
            },
        )

        summary["groups"][group] = metrics

        remaining = sum(
            1 for record in merged if record.get("error")
        )
        judge_errors = sum(
            1 for record in merged if record.get("judge_error")
        )
        print(f"已写入：{out_path}")
        print(
            f"{group}: 剩余生成错误 {remaining} 条，"
            f"judge 错误 {judge_errors} 条"
        )

    retry_summary = args.out_dir / "summary_retry.json"
    write_json(retry_summary, summary)
    print(f"\n汇总已写入：{retry_summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
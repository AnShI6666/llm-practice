"""只重算已有评测结果的指标，不调用任何 API。"""
from __future__ import annotations

from typing import Any, cast
import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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
    parser.add_argument("--timestamp", default="20261201-212121")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/eval_results"),
    )
    args = parser.parse_args()

    paths = {
        "b0": args.out_dir / f"{args.timestamp}_b0.json",
        "b1": args.out_dir / f"{args.timestamp}_b1_retry.json",
        "b2": args.out_dir / f"{args.timestamp}_b2_retry.json",
    }
    summary_path = args.out_dir / "summary_retry.json"
    summary = load(summary_path)

    for group, path in paths.items():
        data = load(path)
        metrics = compute_group_metrics(data["records"])
        data["metrics"] = metrics
        write(path, data)

        summary["groups"][group] = metrics
        print(group, "M4 =", metrics["false_abstention_rate"])

    write(summary_path, summary)
    print("已重写：", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
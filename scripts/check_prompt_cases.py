"""只跑指定 id 的 B2，检查 prompt 修改效果。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import load_config
from eval.run_eval import build_answerers, load_dataset
from eval.judge import build_judge

TARGET_IDS = {"q025", "q026", "q030", "q034", "q046", "q048"}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    samples = [
        sample
        for sample in load_dataset(Path("eval/dataset.jsonl"))
        if sample["id"] in TARGET_IDS
    ]

    answerers, _ = build_answerers(cfg, ["b2"])
    answerer = answerers["b2"]
    judge = build_judge()

    for sample in samples:
        result = answerer.answer(str(sample["question"]))
        print("=" * 70)
        print(
            f"{sample['id']} | {sample['type']} | "
            f"abstained={result.abstained}"
        )
        print(result.answer)
        print(
            "citations:",
            [(c.marker, c.chunk_id) for c in result.citations],
        )
        if not sample["should_abstain"]:
            judged = judge.judge_correctness(
                str(sample["question"]),
                str(sample["gold_answer"]),
                result.answer,
            )
            print(f"judge: {judged.verdict} | {judged.reason}")


if __name__ == "__main__":
    main()
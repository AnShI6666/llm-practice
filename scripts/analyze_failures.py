"""给失败样本补检索诊断：只重检索，不重新生成。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import load_config
from core.context import ContextBudget, trim_by_budget
from core.embedding import EmbeddingClient
from core.models import Chunk
from core.retrieval import Retriever
from core.vector_store import VectorStore
from eval.metrics import first_gold_rank, is_gold_hit

RESULTS = Path("data/eval_results")
OUT = Path("data/experiments/failure_trace.json")
TOP_K = {"b1": 3, "b2": 8}
BUDGET = ContextBudget(total=8000)


def latest_records(group: str) -> list[dict[str, Any]]:
    files = [
        p for p in RESULTS.glob(f"*_{group}.json")
        if "retry" not in p.name and "pre-" not in p.name
    ]
    if not files:
        raise FileNotFoundError(f"找不到 {group} 的结果文件")
    path = sorted(files)[-1]
    print(f"{group}: {path.name}")
    data = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    return cast(list[dict[str, Any]], data["records"])


def main() -> int:
    cfg = load_config()
    if not cfg.zhipu_api_key:
        raise RuntimeError("缺少 ZHIPU_API_KEY")

    store = VectorStore.load(Path("data/index/faiss.index"))
    retriever = Retriever(
        embed_client=EmbeddingClient(
            api_key=cfg.zhipu_api_key,
            dim=1024,
        ),
        vector_store=store,
    )

    cache: dict[str, list[tuple[Chunk, float]]] = {}
    rows: list[dict[str, Any]] = []

    for group in ("b0", "b1", "b2"):
        for record in latest_records(group):
            if record.get("should_abstain"):
                continue

            judge = cast(dict[str, Any], record.get("judge") or {})
            if judge.get("verdict") == "correct":
                continue

            answer = cast(dict[str, Any], record.get("answer") or {})
            item: dict[str, Any] = {
                "group": group,
                "id": record["id"],
                "type": record["type"],
                "judge": judge.get("verdict"),
                "judge_reason": judge.get("reason", ""),
                "abstained": bool(answer.get("abstained")),
                "question": record["question"],
                "gold_answer": record.get("gold_answer", ""),
            }

            top_k = TOP_K.get(group)

            if top_k is None:
                item.update(
                    candidates=[],
                    chosen=[],
                    gold_rank=None,
                    chosen_gold=False,
                    gold_hit_count=0,
                )
            else:
                question = str(record["question"])
                if question not in cache:
                    # 统一先检 top8，B1 再截前 3，避免重复调 embedding
                    cache[question] = retriever.retrieve(question, top_k=8)

                candidates = cache[question][:top_k]
                chosen = (
                    trim_by_budget(
                        [c for c, _ in candidates],
                        BUDGET,
                        strategy="by_budget_with_floor",
                    )
                    if group == "b2"
                    else [c for c, _ in candidates]
                )

                item.update(
                    candidates=[
                        {
                            "rank": rank,
                            "chunk_id": chunk.chunk_id,
                            "score": round(float(score), 6),
                            "gold_hit": is_gold_hit(chunk, record),
                        }
                        for rank, (chunk, score) in enumerate(
                            candidates, start=1
                        )
                    ],
                    chosen=[c.chunk_id for c in chosen],
                    gold_rank=first_gold_rank(
                        record,
                        candidates,
                        top_k=top_k,
                    ),
                    chosen_gold=any(is_gold_hit(c, record) for c in chosen),
                    gold_hit_count=sum(
                        1 for c in chosen if is_gold_hit(c, record)
                    ),
                )

            rows.append(item)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"写入 {OUT}，共 {len(rows)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
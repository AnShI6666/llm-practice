"""一键跑 B0/B1/B2 三组评测。

用法：
    python eval/run_eval.py --groups b0,b1,b2 --out data/eval_results/

输出：
    data/eval_results/
    ├── 20261201-2100_b0.json
    ├── 20261201-2100_b1.json
    ├── 20261201-2100_b2.json
    └── summary.json

设计原则：
1. 三组共用同一个 LLM、同一个索引、同一批问题；
2. 每组保留完整逐条记录，方便面试时回查“这条为什么错”；
3. 单条失败不炸整组，记录 error 后继续；
4. judge 只判 should_abstain=false 的样本；
5. M5 统一用 top_k=5 单独检索，不受生成时 top_k 影响。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import load_config
from core.context import ContextBudget
from core.embedding import EmbeddingClient
from core.exceptions import ConfigError
from core.generator import Generator
from core.llm_client import LLMClient
from core.models import Config, RagAnswer
from core.rag import RAGPipeline
from core.reranker import RerankRetriever, ZhipuReranker
from core.retrieval import Retriever, RetrieverLike
from core.vector_store import VectorStore
from eval.baselines import (
    Answerer,
    FullRagAnswerer,
    NaiveRagAnswerer,
    NoRetrievalAnswerer,
)
from eval.judge import Judge, JudgeError, build_judge
from eval.metrics import compute_group_metrics, first_gold_rank

M5_TOP_K = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="跑 B0/B1/B2 三组评测")
    parser.add_argument(
        "--groups",
        default="b0,b1,b2",
        help="要跑的组，逗号分隔：b0,b1,b2",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dataset.jsonl"),
        help="评测集路径",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/eval_results"),
        help="结果输出目录",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只跑前 N 条，用于冒烟测试",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="只生成答案，不调 judge（省 API，但 M1 为空）",
    )
    parser.add_argument(
        "--b2-top-k",
        type=int,
        default=8,
        help="B2 生成时送入的块数，默认 8",
    )
    parser.add_argument(
        "--b2-budget-total",
        type=int,
        default=8000,
        help="B2 的 ContextBudget.total，默认 8000",
    )
    parser.add_argument(
        "--b2-strategy",
        default="by_budget_with_floor",
        choices=["by_budget", "by_budget_with_floor"],
        help="B2 的上下文裁剪策略",
    )
    parser.add_argument(
        "--b2-rerank",
        action="store_true",
        help="B2 生成前启用 rerank（只影响 B2，不影响 M5）",
    )
    parser.add_argument(
        "--b2-recall-k",
        type=int,
        default=20,
        help="rerank 前召回多少候选，默认 20",
    )
    return parser


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 评测集，并做最基本的字段检查。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到评测集：{path}")

    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"{path}:{lineno} 顶层必须是对象")

        for field in ("id", "type", "question", "should_abstain"):
            if field not in data:
                raise ValueError(f"{path}:{lineno} 缺少字段 {field}")

        if not data["should_abstain"] and not str(
            data.get("gold_answer", "")
        ).strip():
            raise ValueError(
                f"{path}:{lineno} 是 should_abstain=false，但 gold_answer 为空"
            )

        rows.append(data)

    if not rows:
        raise ValueError(f"评测集为空：{path}")
    return rows


def build_llm(cfg: Config) -> LLMClient:
    """三组共用同一个生成模型和同一组参数。"""
    return LLMClient(
        api_key=cfg.api_key,
        model=cfg.model,
        base_url=cfg.base_url,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
        temperature=0.0,
    )


def build_retriever(cfg: Config) -> Retriever:
    """B1/B2 共用同一个索引和 embedding 模型。"""
    if not cfg.zhipu_api_key:
        raise RuntimeError(
            "缺少 ZHIPU_API_KEY，B1/B2 需要它做向量检索"
        )

    index_path = Path("data/index/faiss.index")
    if not index_path.with_suffix(".faiss").exists():
        raise FileNotFoundError(
            "找不到索引，请先运行 scripts/build_index.py"
        )

    store = VectorStore.load(index_path)
    embed_client = EmbeddingClient(
        api_key=cfg.zhipu_api_key,
        dim=1024,
    )
    return Retriever(embed_client, store)


def build_answerers(
    cfg: Config,
    groups: list[str],
    b2_top_k: int = 8,
    b2_budget_total: int = 8000,
    b2_strategy: str = "by_budget_with_floor",
    b2_rerank: bool = False,
    b2_recall_k: int = 20,
) -> tuple[dict[str, Answerer], Retriever | None]:
    """按组构建回答器。三组共享 LLM；B1/B2 共享 retriever。"""
    llm = build_llm(cfg)
    answerers: dict[str, Answerer] = {}
    retriever: Retriever | None = None

    if "b1" in groups or "b2" in groups:
        retriever = build_retriever(cfg)

    if "b0" in groups:
        answerers["b0"] = NoRetrievalAnswerer(llm)

    if "b1" in groups:
        assert retriever is not None
        answerers["b1"] = NaiveRagAnswerer(
            retriever=retriever,
            llm=llm,
            top_k=3,
        )

    if "b2" in groups:
        assert retriever is not None

        pipeline_retriever: RetrieverLike = retriever

        if b2_rerank:
            api_key = cfg.zhipu_api_key
            if not api_key:
                raise RuntimeError(
                    "缺少 ZHIPU_API_KEY，无法启用 rerank"
                )
            reranker = ZhipuReranker(
                api_key=api_key,
                timeout=cfg.timeout,
                max_retries=2,
            )
            pipeline_retriever = RerankRetriever(
                base=retriever,
                reranker=reranker,
                recall_k=b2_recall_k,
                top_k=b2_top_k,
            )

        pipeline = RAGPipeline(
            retriever=pipeline_retriever,
            generator=Generator(llm),
            budget=ContextBudget(total=b2_budget_total),
            top_k=b2_top_k,
            strategy=b2_strategy,
            trace_dir=None,
        )
        answerers["b2"] = FullRagAnswerer(pipeline)

    return answerers, retriever


def precompute_retrieval(
    samples: list[dict[str, Any]],
    retriever: Retriever | None,
) -> dict[str, dict[str, Any] | None]:
    """为 M5 单独做一次 top_k=5 检索。

    注意：这是独立于生成时 top_k 的评测检索。
    B1 生成时 top3、B2 生成时 top8，但 M5 都用同一个 top5。
    """
    cache: dict[str, dict[str, Any] | None] = {}

    for index, sample in enumerate(samples, start=1):
        sample_id = str(sample["id"])

        if retriever is None or not sample.get("gold_spans"):
            cache[sample_id] = None
            continue

        candidates = retriever.retrieve(
            str(sample["question"]),
            top_k=M5_TOP_K,
        )
        rank = first_gold_rank(
            sample,
            candidates,
            top_k=M5_TOP_K,
        )
        cache[sample_id] = {
            "rank": rank,
            "recall": 1 if rank is not None else 0,
            "rr": 1.0 / rank if rank is not None else 0.0,
        }

        print(
            f"[M5] {index}/{len(samples)} {sample_id} "
            f"rank={rank}",
            flush=True,
        )

    return cache


def run_group(
    group: str,
    answerer: Answerer,
    samples: list[dict[str, Any]],
    judge: Judge | None,
    retrieval_cache: dict[str, dict[str, Any] | None],
) -> list[dict[str, Any]]:
    """跑一组，返回逐条记录。"""
    records: list[dict[str, Any]] = []

    for index, sample in enumerate(samples, start=1):
        question = str(sample["question"])
        sample_id = str(sample["id"])
        print(
            f"[{group}] {index}/{len(samples)} {sample_id} ...",
            flush=True,
        )

        error: str | None = None
        try:
            answer = answerer.answer(question)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            print(f"  ! 生成失败：{error}", flush=True)
            answer = RagAnswer(
                question=question,
                answer="",
                abstained=False,
            )

        record: dict[str, Any] = {
            "id": sample_id,
            "type": sample.get("type"),
            "question": question,
            "gold_answer": sample.get("gold_answer", ""),
            "gold_doc": sample.get("gold_doc"),
            "gold_spans": sample.get("gold_spans", []),
            "should_abstain": bool(sample["should_abstain"]),
            "answer": answer.model_dump(mode="json"),
            "judge": None,
            "judge_error": None,
            "error": error,
            "retrieval": (
                retrieval_cache.get(sample_id)
                if group != "b0"
                else None
            ),
        }

        # 只对“应该回答”的样本调 correctness judge。
        # unanswerable 的 M3 由规则判定，不调 judge。
        if (
            judge is not None
            and error is None
            and not sample["should_abstain"]
        ):
            try:
                result = judge.judge_correctness(
                    question=question,
                    gold_answer=str(sample.get("gold_answer", "")),
                    answer=answer.answer,
                )
                record["judge"] = {
                    "verdict": result.verdict,
                    "reason": result.reason,
                }
            except JudgeError as exc:
                record["judge_error"] = f"JudgeError: {exc}"
                print(f"  ! judge 失败：{exc}", flush=True)
            except Exception as exc:  # noqa: BLE001
                record["judge_error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                print(f"  ! judge 异常：{exc}", flush=True)

        records.append(record)

    return records


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.b2_recall_k < args.b2_top_k:
        parser.error("--b2-recall-k 不能小于 --b2-top-k")

    groups = [
        item.strip().lower()
        for item in args.groups.split(",")
        if item.strip()
    ]
    allowed = {"b0", "b1", "b2"}
    unknown = set(groups) - allowed
    if unknown:
        parser.error(f"未知组：{sorted(unknown)}，只支持 b0/b1/b2")
    if not groups:
        parser.error("至少要选一组")

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        return 1

    try:
        samples = load_dataset(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"评测集错误：{exc}")
        return 1

    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit 必须 >= 1")
        samples = samples[: args.limit]

    print(f"评测集：{args.dataset}，共 {len(samples)} 条")
    print(f"组：{groups}")
    print(f"输出目录：{args.out}")

    try:
        answerers, retriever = build_answerers(
            cfg,
            groups,
            b2_top_k=args.b2_top_k,
            b2_budget_total=args.b2_budget_total,
            b2_strategy=args.b2_strategy,
            b2_rerank=args.b2_rerank,
            b2_recall_k=args.b2_recall_k,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"初始化失败：{type(exc).__name__}: {exc}")
        return 1

    judge: Judge | None = None
    if not args.no_judge:
        try:
            judge = build_judge()
        except Exception as exc:  # noqa: BLE001
            print(f"judge 初始化失败：{type(exc).__name__}: {exc}")
            return 1

    # M5 只对 B1/B2 有意义；B0 没有检索。
    need_retrieval_metrics = any(
        group in ("b1", "b2") for group in groups
    )
    retrieval_cache = (
        precompute_retrieval(samples, retriever)
        if need_retrieval_metrics
        else {}
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict[str, Any]]] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for group in groups:
        print(f"\n===== 开始 {group} =====")
        records = run_group(
            group=group,
            answerer=answerers[group],
            samples=samples,
            judge=judge,
            retrieval_cache=retrieval_cache,
        )
        results[group] = records
        metrics[group] = compute_group_metrics(records)

        group_path = args.out / f"{timestamp}_{group}.json"
        write_json(
            group_path,
            {
                "group": group,
                "timestamp": timestamp,
                "model": cfg.model,
                "metrics_version": "v1",
                "dataset": str(args.dataset),
                "n": len(records),
                "records": records,
            },
        )
        print(f"已写入：{group_path}")

    summary = {
        "timestamp": timestamp,
        "model": cfg.model,
        "metrics_version": "v1",
        "dataset": str(args.dataset),
        "groups": metrics,
    }
    summary_path = args.out / "summary.json"
    write_json(summary_path, summary)

    print("\n===== 汇总 =====")
    for group, data in metrics.items():
        print(
            f"{group}: "
            f"success={data['success_rate']} "
            f"abstention={data['abstention_recall']} "
            f"false_abstention={data['false_abstention_rate']} "
            f"recall@5={data['recall_at_5_main']} "
            f"avg_prompt={data['avg_prompt_tokens']} "
            f"avg_latency={data['avg_latency_ms']}"
        )

    print(f"\n汇总文件：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
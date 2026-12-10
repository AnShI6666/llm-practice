"""检索评测：支持 dense / bm25 / hybrid，算 Recall@1 / Recall@3 / Recall@5 / MRR。"""
import argparse
import json
import sys
import time
from pathlib import Path
from collections import defaultdict
from typing import Any, DefaultDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.bm25 import BM25Index
from core.config import load_config, ConfigError
from core.embedding import EmbeddingClient
from core.models import Chunk, Config
from core.retrieval import (
    BM25Retriever,
    HybridRetriever,
    Retriever,
    RetrieverLike,
)
from core.vector_store import VectorStore
from core.reranker import RerankRetriever, ZhipuReranker

def check_hit(chunk: Chunk, gold_doc: str, gold_spans: list[list[int]]) -> bool:
    """判断检索出的块是否命中了金标区间（区间有交集）。"""
    if chunk.doc_id != gold_doc:
        return False
    for s, e in gold_spans:
        # 半开区间相交判定：[c.start, c.end) 与 [s, e)
        if chunk.start_char < e and chunk.end_char > s:
            return True
    return False


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检索评测")
    parser.add_argument(
        "--retriever",
        choices=("dense", "bm25", "hybrid", "hybrid_rerank"),
        default="dense",
        help="检索器类型（默认 dense）",
    )
    parser.add_argument(
        "--show-top5",
        action="store_true",
        help="打印每条问题的 top5",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="把每条问题的 top5 保存为 JSONL",
    )
    return parser.parse_args()


def _build_retriever(
    name: str,
    cfg: Config,
    store: VectorStore,
) -> RetrieverLike:
    if name == "bm25":
        return BM25Retriever(BM25Index(store.chunks))

    dense = Retriever(
        EmbeddingClient(
            api_key=cfg.zhipu_api_key,
            model="embedding-3",
            dim=1024,
        ),
        store,
    )
    if name == "dense":
        return dense
    if name == "hybrid":
        sparse = BM25Retriever(BM25Index(store.chunks))
        return HybridRetriever(dense, sparse)
    if name == "hybrid_rerank":
        sparse = BM25Retriever(BM25Index(store.chunks))
        hybrid = HybridRetriever(dense, sparse)
        return RerankRetriever(
            hybrid,
            ZhipuReranker(api_key=cfg.zhipu_api_key),
            recall_k=20,
            top_k=5,
        )
    raise ValueError(f"未知检索器: {name}")


def main() -> int:
    args = _parse_args()
    first_ranks: list[int] = []
    retrieval_total_ms = 0.0

    # 1. 初始化配置和检索器
    try:
        cfg = load_config()
    except ConfigError as e:
        print(f"配置错误: {e}")
        return 1

    index_path = Path("data/index/faiss.index")
    if not index_path.with_suffix(".faiss").exists():
        print("错误：找不到索引文件，请先运行 build_index.py")
        return 1

    store = VectorStore.load(index_path)
    retriever = _build_retriever(str(args.retriever), cfg, store)
    print(f"检索器: {args.retriever}")

    # 2. 加载评测集 (兼容 .json 和 .jsonl)
    eval_path = Path("eval/dataset.jsonl")
    if not eval_path.exists():
        print(f"错误：找不到评测集文件 {eval_path}")
        return 1

    items = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 3. 评测参数
    max_k = 5
    metrics = {"R@1": 0, "R@3": 0, "R@5": 0, "MRR": 0.0}
    total_eval_count = 0
    group_stats: DefaultDict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "R@5": 0, "hit_details": []}
    )
    records: list[dict[str, Any]] = []
    print(f"开始评测，加载了 {len(items)} 条样本。\n")

    # 4. 遍历评测集
    for item in items:
        # unanswerable 与 trap 不参与召回率，trap 留给拒答/纠错评测
        if item["type"] in ("unanswerable", "trap"):
            continue
        # 跳过拒答类样本
        if item.get("should_abstain", False):
            continue
        total_eval_count += 1
        q_type = item.get("type", "unknown")
        group_stats[q_type]["total"] += 1
        gold_doc = item["gold_doc"]
        gold_spans = item["gold_spans"]
        # 检索前 5 个
        start = time.perf_counter()
        results = retriever.retrieve(item["question"], top_k=max_k)
        retrieval_total_ms += (time.perf_counter() - start) * 1000

        if args.show_top5:
            print(f"[{item['id']}] {item['question']}")
            for rank, (chunk, score) in enumerate(results, start=1):
                preview = chunk.text[:50].replace("\n", " ")
                print(
                    f"  {rank}. {chunk.chunk_id} | {chunk.doc_id} "
                    f"| {score:.4f} | {preview}"
                )
            print()

        if args.output is not None:
            records.append({
                "id": item["id"],
                "type": q_type,
                "question": item["question"],
                "retriever": args.retriever,
                "top5": [
                    {
                        "rank": rank,
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "score": score,
                        "text": chunk.text,
                    }
                    for rank, (chunk, score) in enumerate(results, start=1)
                ],
            })

        # 找出第一个命中的位置
        first_hit_rank = None
        hit_chunks = []
        for rank, (chunk, score) in enumerate(results, start=1):
            if check_hit(chunk, gold_doc, gold_spans):
                hit_chunks.append((rank, chunk.chunk_id))
                if first_hit_rank is None:
                    first_hit_rank = rank

        # 计算指标
        if first_hit_rank is not None:
            first_ranks.append(first_hit_rank)
            if first_hit_rank == 1:
                metrics["R@1"] += 1
            if first_hit_rank <= 3:
                metrics["R@3"] += 1
            metrics["R@5"] += 1
            metrics["MRR"] += 1.0 / first_hit_rank
            group_stats[q_type]["R@5"] += 1
        else:
            # 记录失败样本
            group_stats[q_type]["hit_details"].append({
                "id": item["id"],
                "question": item["question"],
                "reason": "未命中任何金标区间",
            })

    if total_eval_count == 0:
        print("没有可评测样本。")
        return 0

    # 5. 打印报告
    print("=== Recall@5 总览 ===")
    print(f"全部参与评测数: {total_eval_count} 条 (已排除 unanswerable/trap)")
    print(
        f"Recall@1: {metrics['R@1'] / total_eval_count * 100:.1f}%  "
        f"({metrics['R@1']}/{total_eval_count})"
    )
    print(
        f"Recall@3: {metrics['R@3'] / total_eval_count * 100:.1f}%  "
        f"({metrics['R@3']}/{total_eval_count})"
    )
    print(
        f"Recall@5: {metrics['R@5'] / total_eval_count * 100:.1f}%  "
        f"({metrics['R@5']}/{total_eval_count})"
    )
    print(f"MRR:      {metrics['MRR'] / total_eval_count:.3f}")
    avg_retrieval_ms = retrieval_total_ms / total_eval_count
    print(f"平均检索延迟: {avg_retrieval_ms:.2f} ms/query")

    if isinstance(retriever, RerankRetriever):
        print(f"其中 rerank: {retriever.avg_rerank_ms:.2f} ms/query")
        print(
            f"基础检索: "
            f"{avg_retrieval_ms - retriever.avg_rerank_ms:.2f} ms/query"
        )

    hit_count = len(first_ranks)

    if hit_count == total_eval_count:
        print(f"min_k（100% 召回）: {max(first_ranks)}")
    else:
        missing = total_eval_count - hit_count
        print(
            f"min_k（100% 召回）: 不可达"
            f"（top{max_k} 内 {missing} 条未命中）"
        )

    if isinstance(retriever, RerankRetriever) and retriever.rerank_calls:
        print("\n=== Rerank 延迟 ===")
        print(f"调用次数: {retriever.rerank_calls}")
        print(f"总耗时:   {retriever.total_rerank_ms / 1000:.2f} s")
        print(f"平均延迟: {retriever.avg_rerank_ms:.2f} ms/query")

    print("\n=== 按类型分组 ===")
    for q_type, stats in group_stats.items():
        if stats["total"] > 0:
            print(
                f"{q_type:<12} Recall@5: "
                f"{stats['R@5'] / stats['total'] * 100:.1f}%  "
                f"({stats['R@5']}/{stats['total']})"
            )

    print("\n=== 失败样本 (未命中) ===")
    failed_count = 0
    for q_type, stats in group_stats.items():
        for fail in stats["hit_details"]:
            print(
                f"[{fail['id']}] {q_type:<10} {fail['reason']} "
                f"- 「{fail['question'][:20]}...」"
            )
            failed_count += 1
    if failed_count == 0:
        print("无，全部命中！")

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"\n每条 top5 已保存: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

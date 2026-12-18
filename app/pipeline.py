"""组装 FastAPI 使用的 RAGPipeline。"""
from pathlib import Path

from core.config import ConfigError, load_config
from core.context import ContextBudget
from core.embedding import EmbeddingClient
from core.generator import Generator
from core.llm_client import LLMClient
from core.rag import RAGPipeline
from core.retrieval import Retriever
from core.vector_store import VectorStore

INDEX_PATH = Path("data/index/faiss.index")
DEFAULT_TOP_K = 8
DEFAULT_BUDGET = 8000


def build_pipeline(
    top_k: int = DEFAULT_TOP_K,
    budget: int = DEFAULT_BUDGET,
) -> RAGPipeline:
    """从 .env 和索引组装一条完整问答流水线。"""
    try:
        cfg = load_config()
    except ConfigError as exc:
        raise RuntimeError(f"配置错误：{exc}") from exc

    if not cfg.zhipu_api_key:
        raise RuntimeError("配置错误：缺少 ZHIPU_API_KEY，检索需要它。")

    if not INDEX_PATH.with_suffix(".faiss").exists():
        raise RuntimeError(
            "找不到索引，请先在项目根目录运行："
            "python scripts/build_index.py --corpus data/sample_docs"
        )

    store = VectorStore.load(INDEX_PATH)
    embed_client = EmbeddingClient(api_key=cfg.zhipu_api_key, dim=1024)

    llm = LLMClient(
        api_key=cfg.api_key,
        model=cfg.model,
        base_url=cfg.base_url,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
    )

    return RAGPipeline(
        retriever=Retriever(embed_client, store),
        generator=Generator(llm),
        budget=ContextBudget(total=budget),
        top_k=top_k,
        strategy="by_budget_with_floor",
        trace_dir=Path("data/traces"),
    )


def count_chunks() -> int:
    """读取索引并返回块数量，供 /health 使用。"""
    return len(VectorStore.load(INDEX_PATH))
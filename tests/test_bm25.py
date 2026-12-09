"""BM25 稀疏检索的单元测试。

这些测试不调用真实 API，只验证：
1. 分词是否保留关键 token；
2. 精确 token 能否把对应块排到前面；
3. top_k、空索引、无命中、参数校验等边界；
4. 长度归一化和 IDF 的方向是否正确。
"""
import pytest

from core.bm25 import BM25Index, tokenize
from core.models import Chunk


def _make_chunk(chunk_id: str, text: str, doc_id: str = "d1") -> Chunk:
    """构造一个满足 Chunk 校验的最小测试块。"""
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        start_char=0,
        end_char=len(text),
        char_count=len(text),
        token_estimate=max(1, len(text) // 2),
    )


def _make_corpus() -> list[Chunk]:
    """构造一个覆盖精确术语、普通词和无关键词的测试语料。"""
    return [
        _make_chunk("c1", "家庭网络布线时，Cat5e 线缆可以跑千兆。"),
        _make_chunk("c2", "家庭网络布线时，Cat6 线缆更贵，但也能跑千兆。"),
        _make_chunk("c3", "手冲咖啡建议水温 92 度，粉水比 1:15。"),
        _make_chunk("c4", "测速结果是 94 Mbps，但电脑网线口只有百兆。"),
        _make_chunk("c5", "Git Flow 用 develop 和 release 分支管理版本。"),
    ]


def test_tokenize_lowercases_and_keeps_alnum() -> None:
    """英文转小写，数字和型号要保留。"""
    tokens = tokenize("Git Flow 和 94 Mbps 的 Cat5e")

    assert "git" in tokens
    assert "flow" in tokens
    assert "94" in tokens
    assert "mbps" in tokens
    assert "cat5e" in tokens
    assert all(token == token.lower() for token in tokens)


def test_tokenize_drops_punctuation_only() -> None:
    """纯标点不应该变成 token。"""
    assert tokenize("！！！，。") == []


def test_len_returns_number_of_chunks() -> None:
    index = BM25Index(_make_corpus())
    assert len(index) == 5


def test_cat5e_ranks_first() -> None:
    """精确型号 Cat5e 应该把对应块排第一。"""
    index = BM25Index(_make_corpus())
    results = index.search("Cat5e", top_k=5)

    assert results
    assert results[0][0].chunk_id == "c1"


def test_94_mbps_ranks_in_top3() -> None:
    """任务卡要求：'94 Mbps' 这种精确 token 要能把对应块排进前 3。"""
    index = BM25Index(_make_corpus())
    results = index.search("94 Mbps", top_k=5)
    ids = [chunk.chunk_id for chunk, _ in results]

    assert "c4" in ids[:3]
    assert ids[0] == "c4"

    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_top_k_limits_results() -> None:
    """top_k 只返回前 k 条。"""
    index = BM25Index(_make_corpus())
    results = index.search("千兆", top_k=2)

    assert len(results) == 2


def test_top_k_zero_returns_empty() -> None:
    index = BM25Index(_make_corpus())
    assert index.search("Cat5e", top_k=0) == []


def test_no_match_returns_empty() -> None:
    """查询词在语料里一个都没出现时，返回空列表。"""
    index = BM25Index(_make_corpus())
    assert index.search("完全不存在的词xyz", top_k=5) == []


def test_empty_index_returns_empty() -> None:
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("Cat5e") == []


def test_invalid_k1_and_b_raise() -> None:
    with pytest.raises(ValueError):
        BM25Index([], k1=0)
    with pytest.raises(ValueError):
        BM25Index([], b=-0.1)
    with pytest.raises(ValueError):
        BM25Index([], b=1.1)


def test_tie_break_by_chunk_id() -> None:
    """分数相同时按 chunk_id 升序，保证结果稳定。"""
    index = BM25Index([
        _make_chunk("c_b", "Cat5e"),
        _make_chunk("c_a", "Cat5e"),
    ])
    results = index.search("Cat5e", top_k=2)

    assert [chunk.chunk_id for chunk, _ in results] == ["c_a", "c_b"]


def test_short_doc_scores_higher_than_long_doc() -> None:
    """同样命中一次，短文档应该比长文档得分高（b 的长度惩罚）。"""
    index = BM25Index([
        _make_chunk("c_short", "Cat5e"),
        _make_chunk("c_long", "Cat5e " + "网络 " * 20),
    ])
    results = index.search("Cat5e", top_k=2)

    assert results[0][0].chunk_id == "c_short"
    assert results[0][1] > results[1][1]


def test_rare_term_has_higher_idf() -> None:
    """只出现在 1 个块里的词，IDF 应高于出现在所有块里的词。"""
    index = BM25Index([
        _make_chunk("c1", "Cat5e 网络"),
        _make_chunk("c2", "网络"),
        _make_chunk("c3", "网络"),
    ])

    assert index._idf["cat5e"] > index._idf["网络"]

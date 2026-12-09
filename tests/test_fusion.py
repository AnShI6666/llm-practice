"""RRF 融合的单元测试。"""
import pytest

from core.retrieval import rrf_fuse


def test_shared_second_beats_single_first() -> None:
    """两个列表都排第 2，应该高于只在其中一个列表排第 1。"""
    fused = rrf_fuse(
        [
            ["b", "a"],
            ["c", "a"],
        ],
        k=60,
    )

    assert fused["a"] > fused["b"]
    assert fused["a"] > fused["c"]


def test_rank_starts_at_one() -> None:
    """第 1 名的分数是 1/(k+1)，不是 1/(k+0)。"""
    assert rrf_fuse([["a"]], k=60) == {"a": 1.0 / 61}


def test_empty_rankings_returns_empty_dict() -> None:
    assert rrf_fuse([], k=60) == {}


def test_negative_k_raises() -> None:
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], k=-1)


def test_same_id_in_one_ranking_counted_once() -> None:
    """同一个列表里重复的 id 不应该重复加分。"""
    fused = rrf_fuse([["a", "a"]], k=0)

    assert fused["a"] == 1.0

"""BM25 稀疏检索：按词面重合度给文本块打分。"""
from __future__ import annotations
import math
from collections import Counter
import jieba
from core.models import Chunk

# 这些词如果被 jieba 切碎，BM25 就匹配不到精确 token。
# 统一用小写注册，因为 tokenize() 会先 lower()。
CUSTOM_WORDS = ("git flow","cat5e","cat6","embedding","faiss","rag","rerank","bm25","rrf",
                "release","release/*","5g","mesh","cs2","n3","94 mbps","94mbps",)
for _word in CUSTOM_WORDS:
    jieba.add_word(_word)

def tokenize(text:str) -> list[str]:
    """把中英文混合文本切成BM25用的token。"""
    tokens = (t.strip().lower() for t in jieba.lcut(text))
    return [
        token
        for token in tokens
        if token and any(ch.isalnum() for ch in token)
    ]
class BM25Index:
    """BM25Okapi 实现。
    公式（每个query词 t 对文档 d 的贡献）：
    IDF(t)*(tf*(k1+1))
    /(tf+k1*(1-b+b*len(d)/avg_len))

    IDF(t):词t的词频稀有度，越少越大、tf：词频、k1：词频饱和速度、b：长度惩罚强度、len（d）：文档长度（token数）、avg_len：平均文档长度。

    k1控制词频饱和；b控制长度归一化
    """
    def __init__(self,chunks:list[Chunk],k1:float=1.5,b:float=0.75)->None:
        if k1<=0:
            raise ValueError("k1必须大于0")
        if not 0<=b<=1:
            raise ValueError("b必须在0和1之间")

        self.k1 = k1
        self.b = b
        self._chunks = list(chunks)

        self._doc_tokens: list[list[str]] = [
            tokenize(chunk.text) for chunk in self._chunks
        ]
        self._doc_len = [len(tokens) for tokens in self._doc_tokens]
        self._tf: list[Counter[str]] = [
            Counter(tokens) for tokens in self._doc_tokens
        ]

        self._n = len(self._chunks)
        self._avgdl = (
            sum(self._doc_len) / self._n
            if self._n
            else 0.0
        )

        # 文档频率：一个词出现在多少个块里
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            df.update(set(tokens))

        # 加 1 的写法保证 IDF 非负，避免 BM25 出现负分。
        self._idf: dict[str, float] = {
            token: math.log(
                1.0 + (self._n - count + 0.5) / (count + 0.5)
            )
            for token, count in df.items()
        }

    def __len__(self) -> int:
        return self._n

    def search(self,query: str,top_k: int = 5,) -> list[tuple[Chunk, float]]:
        """返回 [(chunk, bm25_score), ...]，按分数降序。"""
        if top_k <= 0 or self._n == 0 or self._avgdl == 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, str, Chunk]] = []

        for chunk, tf, doc_len in zip(self._chunks,self._tf,self._doc_len,strict=True,):
            score = 0.0

            for token in query_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue

                idf = self._idf.get(token, 0.0)
                denominator = freq + self.k1 * (
                        1 - self.b
                        + self.b * doc_len / self._avgdl
                )
                score += idf * (
                        freq * (self.k1 + 1) / denominator
                )

            if score > 0:
                scored.append((score, chunk.chunk_id, chunk))

        # 分数降序；分数相同时按 chunk_id 排序，保证结果稳定
        scored.sort(key=lambda item: (-item[0], item[1]))

        return [
            (chunk, score)
            for score, _, chunk in scored[:top_k]
        ]
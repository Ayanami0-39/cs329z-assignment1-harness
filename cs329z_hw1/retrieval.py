from __future__ import annotations

import math
from dataclasses import dataclass

from cs329z_hw1.tokenizer import tokenize


@dataclass
class BM25Index:
    n: int
    avgdl: float
    lengths: list[int]
    postings: dict[str, list[tuple[int, int]]]


def build_bm25(docs: list[str]) -> BM25Index:
    lengths = []
    postings: dict[str, list[tuple[int, int]]] = {}
    # 对每个文档进行分词并统计词频
    for doc_id, text in enumerate(docs):
        tokens = tokenize(text)
        lengths.append(len(tokens))
        counts: dict[str, int] = {}
        # 统计词频
        for term in tokens:
            counts[term] = counts.get(term, 0) + 1
        # 构建倒排索引
        for term, tf in counts.items():
            postings.setdefault(term, []).append((doc_id, tf))
    return BM25Index(
        n=len(docs),
        avgdl=(sum(lengths) / len(lengths)) if lengths else 0.0,
        lengths=lengths,
        postings=postings,
    )


def search_bm25(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    bm25_k1 = 1.5
    bm25_b = 0.75

    if k <= 0 or index.n == 0:
        return []
    scores: dict[int, float] = {}
    # 对查询文本进行分词并去重
    for term in set(tokenize(query)):
        # 从倒排索引中取出包含该词项 term 的所有文档记录
        entries = index.postings.get(term)
        if not entries:
            continue
        n = len(entries)
        # 逆文档频率（IDF）计算
        idf = math.log((index.n - n + 0.5) / (n + 0.5) + 1)
        # Score(D, q_i) 计算
        for doc_id, tf in entries:
            length = index.lengths[doc_id]
            norm = bm25_k1 * ((1 - bm25_b) + bm25_b * length / index.avgdl) if index.avgdl else 1.5
            contribution = idf * tf * (bm25_k1 + 1) / (tf + norm)
            scores[doc_id] = scores.get(doc_id, 0.0) + contribution
    # 确定性排序输出
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]

"""Поиск по корпусу. MVP: BM25 по словам."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


@dataclass
class SearchHit:
    doc_id: str
    score: float
    rank: int
    text: str
    source: str


class BM25Searcher:
    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs
        self._tokens = [tokenize(d.get("text") or "") for d in docs]
        self._bm25 = BM25Okapi(self._tokens)

    def search(self, query: str, k: int = 20) -> list[SearchHit]:
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        # argsort убывающий
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[SearchHit] = []
        for rank, idx in enumerate(order[:k], start=1):
            doc = self.docs[idx]
            hits.append(
                SearchHit(
                    doc_id=doc["doc_id"],
                    score=float(scores[idx]),
                    rank=rank,
                    text=doc.get("text") or "",
                    source=doc.get("source") or "",
                )
            )
        return hits


def fuse_rrf(
    rankings: list[list[SearchHit]],
    limit: int,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[SearchHit]:
    """Склеивает списки по месту. weights — сила каждого списка, не сырой балл."""
    if weights is None:
        weights = [1.0] * len(rankings)
    scores: dict[str, float] = {}
    best: dict[str, SearchHit] = {}
    for hits, weight in zip(rankings, weights):
        if weight <= 0:
            continue
        for hit in hits:
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + weight / (k + hit.rank)
            prev = best.get(hit.doc_id)
            if prev is None or hit.rank < prev.rank:
                best[hit.doc_id] = hit
    ordered = sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)[:limit]
    fused: list[SearchHit] = []
    for rank, doc_id in enumerate(ordered, start=1):
        src = best[doc_id]
        fused.append(
            SearchHit(
                doc_id=doc_id,
                score=scores[doc_id],
                rank=rank,
                text=src.text,
                source=src.source,
            )
        )
    return fused

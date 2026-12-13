"""Метрики самопроверки по эталонам (эталоны не в индексе)."""

from __future__ import annotations

from typing import Any


def best_gold_rank(
    retrieved_ids: list[str],
    gold_ids: list[str],
) -> int | None:
    """1-based rank лучшего эталонного id; None если не найден."""
    if not gold_ids:
        return None
    gold = set(gold_ids)
    for i, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold:
            return i
    return None


def recall_at_k(
    retrieved_ids: list[str],
    gold_ids: list[str],
    k: int = 5,
) -> float | None:
    if not gold_ids:
        return None
    top = set(retrieved_ids[:k])
    hit = sum(1 for g in gold_ids if g in top)
    return hit / len(gold_ids)


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = [r["best_gold_rank"] for r in rows if r.get("best_gold_rank") is not None]
    recalls = [r["recall_at_5"] for r in rows if r.get("recall_at_5") is not None]
    nf = [r for r in rows if r.get("gold_status") == "not_found"]
    nf_ok = sum(1 for r in nf if r.get("pred_status") == "not_found")
    return {
        "n": len(rows),
        "mean_best_gold_rank": (sum(ranks) / len(ranks)) if ranks else None,
        "mean_recall_at_5": (sum(recalls) / len(recalls)) if recalls else None,
        "not_found_accuracy": (nf_ok / len(nf)) if nf else None,
        "not_found_n": len(nf),
    }

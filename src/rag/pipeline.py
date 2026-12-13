"""MVP-пайплайн: BM25 → LM Studio → JSON-ответ."""

from __future__ import annotations

from typing import Any

from .eval import best_gold_rank, recall_at_k
from .generate import generate_answer
from .search import BM25Searcher


def answer_one(
    question_row: dict[str, Any],
    searcher: BM25Searcher,
    *,
    model: str,
    top_k: int = 5,
    retrieve_k: int = 20,
    temperature: float = 0.0,
    base_url: str = "http://127.0.0.1:1234/v1",
    system_prompt: str | None = None,
    gold: dict[str, Any] | None = None,
) -> dict[str, Any]:
    qid = question_row["id"]
    question = question_row["question"]
    hits = searcher.search(question, k=retrieve_k)
    retrieved_ids = [h.doc_id for h in hits]

    gen = generate_answer(
        question,
        hits,
        model=model,
        base_url=base_url,
        temperature=temperature,
        top_k=top_k,
        system_prompt=system_prompt,
    )

    out: dict[str, Any] = {
        "id": qid,
        "status": gen["status"],
        "answer": gen["answer"],
        "source_ids": gen["source_ids"],
        "retrieved_ids": gen["retrieved_ids"],
        "retrieve_all_ids": retrieved_ids,
        "top_scores": [h.score for h in hits[:top_k]],
    }

    if gold is not None:
        gold_ids = gold.get("relevant_doc_ids") or []
        out["gold_status"] = gold.get("status")
        out["gold_ids"] = gold_ids
        out["best_gold_rank"] = best_gold_rank(retrieved_ids, gold_ids)
        out["recall_at_5"] = recall_at_k(retrieved_ids, gold_ids, k=5)
        out["pred_status"] = gen["status"]

    return out

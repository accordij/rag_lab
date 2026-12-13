"""Общий прогон эксперимента: ноутбуки не копируют цикл и запись журнала."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
import psutil

from .config import RunConfig
from .dense import DenseSearcher
from .eval import best_gold_rank, recall_at_k, summarize_run
from .load_data import load_eval_set, load_jsonl
from .pipeline import answer_one
from .search import BM25Searcher, SearchHit, fuse_rrf
from .split import inject_part_hits, part_queries, pick_new_hits, split_question

JOURNAL_COLUMNS = [
    "run_id",
    "recall_at_5",
    "mean_best_gold_rank",
    "not_found_верно",
    "время_сек",
    "память_мб",
    "вывод_одной_фразой",
]


def build_bm25(docs: list[dict[str, Any]]) -> BM25Searcher:
    t0 = time.perf_counter()
    searcher = BM25Searcher(docs)
    print(f"BM25 готов за {time.perf_counter() - t0:.2f} с", flush=True)
    return searcher


def build_dense(docs: list[dict[str, Any]], cfg: RunConfig) -> DenseSearcher:
    return DenseSearcher(
        docs,
        model=cfg.embed_model,
        base_url=cfg.base_url,
        cache_dir=cfg.root / "outputs" / "cache",
        backend=cfg.embed_backend,
        doc_prefix=cfg.doc_prefix,
        query_prefix=cfg.query_prefix,
    )


class HybridSearcher:
    def __init__(
        self,
        bm25: BM25Searcher,
        dense: DenseSearcher,
        retrieve_k: int,
        bm25_weight: float = 1.0,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.retrieve_k = retrieve_k
        self.bm25_weight = bm25_weight

    def search(self, query: str, k: int = 20) -> list[SearchHit]:
        pool = max(k, self.retrieve_k)
        return fuse_rrf(
            [self.bm25.search(query, k=pool), self.dense.search(query, k=pool)],
            limit=k,
            weights=[self.bm25_weight, 1.0],
        )


def make_searcher(docs: list[dict[str, Any]], cfg: RunConfig):
    if cfg.search == "bm25":
        return build_bm25(docs)
    if cfg.search == "dense":
        return build_dense(docs, cfg)
    if cfg.search == "hybrid":
        return HybridSearcher(
            build_bm25(docs),
            build_dense(docs, cfg),
            cfg.retrieve_k,
            bm25_weight=cfg.bm25_weight,
        )
    raise ValueError(f"unknown search: {cfg.search}")


def retrieval_rows(
    searcher,
    questions: list[dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    *,
    retrieve_k: int,
) -> list[dict[str, Any]]:
    rows = []
    total = len(questions)
    for i, q in enumerate(questions, 1):
        gold = answers[q["id"]]
        gold_ids = gold.get("relevant_doc_ids") or []
        hits = searcher.search(q["question"], k=retrieve_k)
        ids = [h.doc_id for h in hits]
        row = {
            "id": q["id"],
            "gold_status": gold.get("status"),
            "gold_ids": gold_ids,
            "retrieve_all_ids": ids,
            "best_gold_rank": best_gold_rank(ids, gold_ids),
            "recall_at_5": recall_at_k(ids, gold_ids, k=5),
            "pred_status": None,
        }
        rows.append(row)
        print(
            f"[{i}/{total}] {q['id']}: rank={row['best_gold_rank']} recall@5={row['recall_at_5']}",
            flush=True,
        )
    return rows


def append_journal(cfg: RunConfig, summary: dict[str, Any], conclusion: str) -> pd.DataFrame:
    journal_path = cfg.root / "experiments" / "journal.csv"
    row = {
        "run_id": cfg.run_id,
        "recall_at_5": summary.get("mean_recall_at_5"),
        "mean_best_gold_rank": summary.get("mean_best_gold_rank"),
        "not_found_верно": summary.get("not_found_accuracy"),
        "время_сек": summary.get("время_сек"),
        "память_мб": summary.get("память_мб"),
        "вывод_одной_фразой": conclusion,
    }
    if journal_path.exists():
        journal = pd.read_csv(journal_path)
        journal = journal.drop(columns=[c for c in journal.columns if c not in JOURNAL_COLUMNS], errors="ignore")
        journal = journal[journal["run_id"] != cfg.run_id]
    else:
        journal = pd.DataFrame(columns=JOURNAL_COLUMNS)
    journal = pd.concat([journal, pd.DataFrame([row])], ignore_index=True)
    journal = journal.reindex(columns=JOURNAL_COLUMNS)
    journal.to_csv(journal_path, index=False)
    return journal


def run_experiment(cfg: RunConfig) -> dict[str, Any]:
    """Полный прогон с генерацией ответа. Для сравнения поисков без LLM — compare_search."""
    data = cfg.root / "RAG_task"
    exp = cfg.root / "experiments"
    out = cfg.root / "outputs"
    out.mkdir(exist_ok=True)

    questions, answers = load_eval_set(data, exp, cfg.test_mode)
    docs = load_jsonl(data / "corpus.jsonl")
    print(f"{cfg.run_id}: docs={len(docs)} questions={len(questions)} search={cfg.search}", flush=True)
    searcher = make_searcher(docs, cfg)

    proc = psutil.Process()
    mem0 = proc.memory_info().rss / (1024 * 1024)
    rows: list[dict[str, Any]] = []
    preds: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    total = len(questions)
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{total}] → {q['id']}: {q['question'][:70]}", flush=True)
        row = answer_one(
            q,
            searcher,
            model=cfg.model,
            top_k=cfg.top_k,
            retrieve_k=cfg.retrieve_k,
            temperature=cfg.temperature,
            base_url=cfg.base_url,
            system_prompt=cfg.system_prompt,
            gold=answers[q["id"]],
        )
        rows.append(row)
        preds.append({k: row[k] for k in ("id", "status", "answer", "source_ids", "retrieved_ids")})
        print(
            f"  {row['id']}: pred={row['status']} gold={row['gold_status']} "
            f"rank={row['best_gold_rank']} recall@5={row['recall_at_5']}",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    summary = summarize_run(rows)
    summary.update({
        "время_сек": round(elapsed, 2),
        "память_мб": round(max(mem0, proc.memory_info().rss / (1024 * 1024)), 1),
    })
    print("SUMMARY:", summary, flush=True)

    pred_path = out / f"{cfg.run_id}_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for pred in preds:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    safe = [{k: v for k, v in r.items() if k != "raw_model"} for r in rows]
    (out / f"{cfg.run_id}_detail.json").write_text(
        json.dumps(
            {"summary": summary, "model": cfg.model, "system_prompt": cfg.system_prompt, "rows": safe},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    journal = append_journal(cfg, summary, cfg.conclusion)
    print("saved:", pred_path, flush=True)
    return {"summary": summary, "journal": journal, "rows": rows}


def compare_search(cfg: RunConfig) -> dict[str, Any]:
    """Только поиск, без генерации. cfg.search = dense или hybrid. Рядом считается BM25."""
    data = cfg.root / "RAG_task"
    exp = cfg.root / "experiments"
    questions, answers = load_eval_set(data, exp, cfg.test_mode)
    docs = load_jsonl(data / "corpus.jsonl")
    bm25 = build_bm25(docs)
    dense = build_dense(docs, cfg)
    if cfg.search == "dense":
        target = dense
    elif cfg.search == "hybrid":
        target = HybridSearcher(bm25, dense, cfg.retrieve_k, bm25_weight=cfg.bm25_weight)
    else:
        raise ValueError("compare_search ждёт search=dense или hybrid")

    proc = psutil.Process()
    mem0 = proc.memory_info().rss / (1024 * 1024)
    print("--- BM25 ---", flush=True)
    t0 = time.perf_counter()
    base_rows = retrieval_rows(bm25, questions, answers, retrieve_k=cfg.retrieve_k)
    base_sec = time.perf_counter() - t0
    print(f"--- {cfg.search} ---", flush=True)
    t1 = time.perf_counter()
    new_rows = retrieval_rows(target, questions, answers, retrieve_k=cfg.retrieve_k)
    new_sec = time.perf_counter() - t1

    base_sum = summarize_run(base_rows)
    new_sum = summarize_run(new_rows)
    new_sum.update({
        "время_сек": round(new_sec, 2),
        "память_мб": round(max(mem0, proc.memory_info().rss / (1024 * 1024)), 1),
    })
    print("BM25", base_sum, f"sec={base_sec:.2f}", flush=True)
    print(cfg.search, new_sum, flush=True)
    journal = append_journal(cfg, new_sum, cfg.conclusion)
    detail = {
        "bm25": base_sum,
        "target": new_sum,
        "per_question": [
            {
                "id": a["id"],
                "bm25_rank": a["best_gold_rank"],
                "bm25_recall@5": a["recall_at_5"],
                "new_rank": b["best_gold_rank"],
                "new_recall@5": b["recall_at_5"],
            }
            for a, b in zip(base_rows, new_rows)
        ],
    }
    out = cfg.root / "outputs" / f"{cfg.run_id}_retrieval.json"
    out.write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out, flush=True)
    print(
        f"ИТОГ {cfg.run_id}: recall@5={new_sum.get('mean_recall_at_5')} "
        f"средний_ранг={new_sum.get('mean_best_gold_rank')}",
        flush=True,
    )
    return None


def compare_split(cfg: RunConfig) -> None:
    """Сначала Gemma режет все вопросы, потом Giga ищет. Ответ на вопрос не пишется."""
    if not cfg.split_questions:
        raise ValueError("compare_split ждёт split_questions=True")
    if cfg.split_place not in {"overwrite", "top"}:
        raise ValueError("split_place: overwrite или top")

    data = cfg.root / "RAG_task"
    exp = cfg.root / "experiments"
    questions, answers = load_eval_set(data, exp, cfg.test_mode)
    total = len(questions)
    print(f"режем {total} вопросов моделью {cfg.model}", flush=True)
    parts_by_id: dict[str, list[str]] = {}
    t_split = time.perf_counter()
    for i, q in enumerate(questions, 1):
        try:
            parts = split_question(
                q["question"],
                model=cfg.model,
                base_url=cfg.base_url,
                temperature=cfg.temperature,
            )
        except Exception as exc:
            print(f"[{i}/{total}] {q['id']}: разрез не вышел ({exc}), ищу целиком", flush=True)
            parts = [q["question"]]
        parts_by_id[q["id"]] = parts
        print(f"[{i}/{total}] {q['id']}: частей={len(parts)} | {' | '.join(parts)}", flush=True)
    split_sec = time.perf_counter() - t_split

    docs = load_jsonl(data / "corpus.jsonl")
    dense = build_dense(docs, cfg)
    proc = psutil.Process()
    mem0 = proc.memory_info().rss / (1024 * 1024)
    print(f"--- Giga целиком и разрез ({cfg.split_place}) ---", flush=True)
    t0 = time.perf_counter()
    base_rows: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    per_question: list[dict[str, Any]] = []
    for i, q in enumerate(questions, 1):
        gold = answers[q["id"]]
        gold_ids = gold.get("relevant_doc_ids") or []
        base_hits = dense.search(q["question"], k=cfg.retrieve_k)
        base_ids = [hit.doc_id for hit in base_hits]
        queries = part_queries(q["question"], parts_by_id[q["id"]])
        part_hits = [dense.search(part, k=cfg.retrieve_k) for part in queries]
        added = pick_new_hits(base_hits, part_hits, top_k=cfg.top_k)
        merged = inject_part_hits(
            base_hits,
            added,
            top_k=cfg.top_k,
            limit=cfg.retrieve_k,
            place=cfg.split_place,
        )
        merged_ids = [hit.doc_id for hit in merged]
        base_row = {
            "id": q["id"],
            "gold_status": gold.get("status"),
            "best_gold_rank": best_gold_rank(base_ids, gold_ids),
            "recall_at_5": recall_at_k(base_ids, gold_ids, k=5),
            "pred_status": None,
        }
        new_row = {
            "id": q["id"],
            "gold_status": gold.get("status"),
            "best_gold_rank": best_gold_rank(merged_ids, gold_ids),
            "recall_at_5": recall_at_k(merged_ids, gold_ids, k=5),
            "pred_status": None,
        }
        base_rows.append(base_row)
        new_rows.append(new_row)
        added_ids = [hit.doc_id for hit in added]
        per_question.append({
            "id": q["id"],
            "parts": parts_by_id[q["id"]],
            "added": added_ids,
            "base_rank": base_row["best_gold_rank"],
            "base_recall@5": base_row["recall_at_5"],
            "new_rank": new_row["best_gold_rank"],
            "new_recall@5": new_row["recall_at_5"],
        })
        print(
            f"[{i}/{total}] {q['id']}: "
            f"целиком rank={base_row['best_gold_rank']} recall@5={base_row['recall_at_5']} | "
            f"разрез rank={new_row['best_gold_rank']} recall@5={new_row['recall_at_5']} "
            f"добавлены={added_ids or '—'}",
            flush=True,
        )

    search_sec = time.perf_counter() - t0
    base_sum = summarize_run(base_rows)
    new_sum = summarize_run(new_rows)
    new_sum.update({
        "время_сек": round(split_sec + search_sec, 2),
        "память_мб": round(max(mem0, proc.memory_info().rss / (1024 * 1024)), 1),
    })
    print("целиком", base_sum, flush=True)
    print(f"разрез {cfg.split_place}", new_sum, f"разрез_сек={split_sec:.2f}", flush=True)
    append_journal(cfg, new_sum, cfg.conclusion)
    out = cfg.root / "outputs" / f"{cfg.run_id}_retrieval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps({"whole": base_sum, "split": new_sum, "per_question": per_question}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved:", out, flush=True)
    print(
        f"ИТОГ {cfg.run_id}: recall@5={new_sum.get('mean_recall_at_5')} "
        f"средний_ранг={new_sum.get('mean_best_gold_rank')}",
        flush=True,
    )

"""
Точка входа по ТЗ:

  python solve.py --corpus RAG_task/corpus.jsonl --questions RAG_task/questions_open.jsonl --out outputs/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag.load_data import load_jsonl  # noqa: E402
from rag.pipeline import answer_one  # noqa: E402
from rag.search import BM25Searcher  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="MVP RAG: BM25 + LM Studio")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="google/gemma-4-e4b")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieve-k", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    docs = load_jsonl(args.corpus)
    questions = load_jsonl(args.questions)
    searcher = BM25Searcher(docs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as f:
        for q in questions:
            row = answer_one(
                q,
                searcher,
                model=args.model,
                top_k=args.top_k,
                retrieve_k=args.retrieve_k,
                temperature=args.temperature,
                base_url=args.base_url,
            )
            pred = {
                "id": row["id"],
                "status": row["status"],
                "answer": row["answer"],
                "source_ids": row["source_ids"],
                "retrieved_ids": row["retrieved_ids"],
            }
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            print(f"{row['id']}: {row['status']} | sources={row['source_ids']}")

    print(f"done in {time.perf_counter() - t0:.1f}s → {out_path}")


if __name__ == "__main__":
    main()

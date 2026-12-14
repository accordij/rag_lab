"""
Точка входа по ТЗ:

  python solve.py --corpus corpus.jsonl --questions questions_open.jsonl --out predictions.jsonl

По умолчанию поиск новой Giga и ответ Gemma коротким промптом.
Слова, разрез вопроса и длинный промпт в этот путь не входят: на 12 вопросах они были хуже.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag.embedders import EMBEDDERS, spec_to_config  # noqa: E402
from rag.load_data import load_jsonl  # noqa: E402
from rag.pipeline import answer_one  # noqa: E402
from rag.run import make_searcher  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG: Giga embeddings + Gemma")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="google/gemma-4-e4b")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieve-k", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    spec = EMBEDDERS["giga-480m"]
    cfg = spec_to_config(spec, search="dense")
    cfg.root = ROOT
    cfg.model = args.model
    cfg.base_url = args.base_url
    cfg.top_k = args.top_k
    cfg.retrieve_k = args.retrieve_k
    cfg.temperature = args.temperature
    cfg.generate = True

    docs = load_jsonl(args.corpus)
    questions = load_jsonl(args.questions)
    searcher = make_searcher(docs, cfg)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as f:
        for q in questions:
            row = answer_one(
                q,
                searcher,
                model=cfg.model,
                top_k=cfg.top_k,
                retrieve_k=cfg.retrieve_k,
                temperature=cfg.temperature,
                base_url=cfg.base_url,
                system_prompt=cfg.system_prompt,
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

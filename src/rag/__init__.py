"""Пакет RAG-пайплайна (MVP: BM25 + LM Studio)."""

from .load_data import load_answers_by_id, load_eval_set, load_jsonl
from .pipeline import answer_one
from .search import BM25Searcher

__all__ = [
    "BM25Searcher",
    "answer_one",
    "load_answers_by_id",
    "load_eval_set",
    "load_jsonl",
]

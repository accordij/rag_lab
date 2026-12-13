"""Общие настройки прогонов. Ноутбуки только подставляют run_id и отличия."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RunConfig:
    run_id: str
    test_mode: str = "small"  # small = вопросы задания, full = + доп. вопросы
    search: str = "bm25"  # bm25 | dense | hybrid
    use_bm25: bool = False  # добавить поиск по словам к смыслу
    bm25_weight: float = 1.0  # 1 = слова наравне со смыслом, 0.25 = слова слабее
    split_questions: bool = False  # резать составной вопрос на отдельные истории
    split_place: str = "overwrite"  # overwrite = перезапись хвоста пятёрки, top = доложить сверху
    model: str = "google/gemma-4-e4b"
    embed_model: str = "text-embedding-nomic-embed-text-v1.5"
    embed_backend: str = "lmstudio"  # lmstudio | cpu
    doc_prefix: str | None = None
    query_prefix: str | None = None
    top_k: int = 5
    retrieve_k: int = 20
    temperature: float = 0.0
    base_url: str = "http://127.0.0.1:1234/v1"
    generate: bool = True
    conclusion: str = ""
    root: Path = ROOT

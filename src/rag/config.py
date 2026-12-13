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

"""Поиск по смыслу через эмбеддинги LM Studio. Векторы корпуса кэшируются."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from .search import SearchHit

def prefixes_for(backend: str, model: str) -> tuple[str, str]:
    # nomic в LM Studio ждёт свои префиксы. e5 — другие. Без них поиск врёт.
    if "e5" in model.lower():
        return "passage: ", "query: "
    if backend == "lmstudio":
        return "search_document: ", "search_query: "
    return "", ""


class DenseSearcher:
    def __init__(
        self,
        docs: list[dict[str, Any]],
        *,
        model: str,
        base_url: str,
        cache_dir: Path,
        batch_size: int = 32,
        backend: str = "lmstudio",
        doc_prefix: str | None = None,
        query_prefix: str | None = None,
    ):
        self.docs = docs
        self.model = model
        self.backend = "cpu" if backend == "local" else backend
        self.client = OpenAI(base_url=base_url, api_key="lm-studio") if self.backend == "lmstudio" else None
        self._st = None
        self.batch_size = batch_size if self.backend == "lmstudio" else 16
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe = f"{self.backend}_" + model.replace("/", "_")
        self._vec_path = cache_dir / f"{safe}.npy"
        self._meta_path = cache_dir / f"{safe}.json"
        if self.backend == "cpu" and not self._vec_path.exists():
            legacy = cache_dir / f"local_{model.replace('/', '_')}.npy"
            if legacy.exists():
                self._vec_path = legacy
                self._meta_path = cache_dir / f"local_{model.replace('/', '_')}.json"
        if doc_prefix is None or query_prefix is None:
            doc_prefix, query_prefix = prefixes_for(self.backend, model)
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix
        self.matrix = self._load_or_build()

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self.backend == "cpu":
            if self._st is None:
                from sentence_transformers import SentenceTransformer

                self._st = SentenceTransformer(self.model)
                # короткие новости; длинный контекст BERT съедает память рядом с LM Studio
                self._st.max_seq_length = 256
            arr = np.asarray(
                self._st.encode(texts, normalize_embeddings=True, batch_size=8),
                dtype=np.float32,
            )
            return arr
        resp = self.client.embeddings.create(model=self.model, input=texts)
        ordered = sorted(resp.data, key=lambda d: d.index)
        arr = np.asarray([d.embedding for d in ordered], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _load_or_build(self) -> np.ndarray:
        ids = [d["doc_id"] for d in self.docs]
        if self._vec_path.exists() and self._meta_path.exists():
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            prefixes_ok = (
                "doc_prefix" not in meta
                or (
                    meta.get("doc_prefix") == self.doc_prefix
                    and meta.get("query_prefix") == self.query_prefix
                )
            )
            if meta.get("doc_ids") == ids and meta.get("model") == self.model and prefixes_ok:
                cached = np.load(self._vec_path)
                if self._cache_matches_loaded_model(cached):
                    print(f"эмбеддинги из кэша: {self._vec_path.name}", flush=True)
                    return cached
                print("старый кэш от другой загруженной модели, считаю заново", flush=True)

        parts: list[np.ndarray] = []
        total = len(self.docs)
        for start in range(0, total, self.batch_size):
            chunk = self.docs[start : start + self.batch_size]
            texts = [self.doc_prefix + (d.get("text") or "") for d in chunk]
            parts.append(self._embed(texts))
            done = min(start + self.batch_size, total)
            print(f"эмбеддинги {done}/{total}", flush=True)
        matrix = np.vstack(parts)
        np.save(self._vec_path, matrix)
        self._meta_path.write_text(
            json.dumps(
                {
                    "model": self.model,
                    "backend": self.backend,
                    "doc_prefix": self.doc_prefix,
                    "query_prefix": self.query_prefix,
                    "doc_ids": ids,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"кэш записан: {self._vec_path}", flush=True)
        return matrix

    def _cache_matches_loaded_model(self, cached: np.ndarray) -> bool:
        """Один пост заново. Если LM Studio под тем же id отдаёт другую модель, кэш не берём."""
        if self.backend != "lmstudio" or len(cached) == 0:
            return True
        probe = self.doc_prefix + (self.docs[0].get("text") or "")
        fresh = self._embed([probe])[0]
        diff = float(np.max(np.abs(fresh - cached[0])))
        return diff < 1e-3

    def search(self, query: str, k: int = 20) -> list[SearchHit]:
        q = self._embed([self.query_prefix + query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        hits: list[SearchHit] = []
        for rank, idx in enumerate(order, start=1):
            i = int(idx)
            doc = self.docs[i]
            hits.append(
                SearchHit(
                    doc_id=doc["doc_id"],
                    score=float(scores[i]),
                    rank=rank,
                    text=doc.get("text") or "",
                    source=doc.get("source") or "",
                )
            )
        return hits

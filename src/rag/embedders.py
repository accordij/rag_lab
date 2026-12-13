"""Каталог эмбеддеров. backend говорит, кто считает векторы."""

from __future__ import annotations

from dataclasses import dataclass

from .config import RunConfig

# Для instruct-моделей к вопросу клеится задание, к посту — нет.
_TASK = "Given a web search query, retrieve relevant passages that answer the query"
_INSTRUCT_QUERY = f"Instruct: {_TASK}\nQuery: "


@dataclass(frozen=True)
class EmbedderSpec:
    key: str
    model: str
    backend: str  # lmstudio | cpu
    doc_prefix: str
    query_prefix: str
    note: str
    already_done: bool = False


EMBEDDERS: dict[str, EmbedderSpec] = {
    "nomic": EmbedderSpec(
        key="nomic",
        model="text-embedding-nomic-embed-text-v1.5",
        backend="lmstudio",
        doc_prefix="search_document: ",
        query_prefix="search_query: ",
        note="LM Studio. Уже посчитан, на русском слабый. Заново не гоняй.",
        already_done=True,
    ),
    "e5-small": EmbedderSpec(
        key="e5-small",
        model="text-embedding-multilingual-e5-small",
        backend="lmstudio",
        doc_prefix="passage: ",
        query_prefix="query: ",
        note="LM Studio. Та же семья, что считали на процессоре, но другой движок.",
    ),
    "e5-large-instruct": EmbedderSpec(
        key="e5-large-instruct",
        model="text-embedding-multilingual-e5-large-instruct",
        backend="lmstudio",
        doc_prefix="",
        query_prefix=_INSTRUCT_QUERY,
        note="LM Studio. Крупнее e5-small, к вопросу клеится инструкция.",
    ),
    "bge-m3": EmbedderSpec(
        key="bge-m3",
        model="text-embedding-bge-m3",
        backend="lmstudio",
        doc_prefix="",
        query_prefix="",
        note="LM Studio. Многоязычная, префиксы не нужны.",
    ),
    "qwen3-0.6b": EmbedderSpec(
        key="qwen3-0.6b",
        model="text-embedding-qwen3-embedding-0.6b",
        backend="lmstudio",
        doc_prefix="",
        query_prefix=_INSTRUCT_QUERY,
        note="LM Studio. Небольшая, к вопросу клеится инструкция.",
    ),
    "giga-480m": EmbedderSpec(
        key="giga-480m",
        model="text-embedding-giga-embeddings-0826-480m",
        backend="lmstudio",
        doc_prefix="",
        query_prefix=_INSTRUCT_QUERY,
        note="LM Studio. Новая сборка Giga 480M. Старый кэш был чужой, его не используем.",
    ),
    "e5-small-cpu": EmbedderSpec(
        key="e5-small-cpu",
        model="intfloat/multilingual-e5-small",
        backend="cpu",
        doc_prefix="passage: ",
        query_prefix="query: ",
        note="Процессор, библиотека sentence-transformers. Уже посчитан. Это не LM Studio.",
        already_done=True,
    ),
}


def spec_to_config(spec: EmbedderSpec, *, search: str = "dense") -> RunConfig:
    where = "LM Studio" if spec.backend == "lmstudio" else "процессор"
    kind = "hybrid" if search == "hybrid" else "retrieval"
    if search == "hybrid":
        conclusion = f"{where}: склейка слов и {spec.key}, без генерации ответа."
    else:
        conclusion = f"{where}: {spec.key}. Только поиск, без генерации ответа."
    return RunConfig(
        run_id=f"{spec.backend}_{spec.key}_{kind}_small",
        search=search,
        embed_model=spec.model,
        embed_backend=spec.backend,
        doc_prefix=spec.doc_prefix,
        query_prefix=spec.query_prefix,
        generate=False,
        conclusion=conclusion,
    )

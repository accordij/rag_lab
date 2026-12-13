"""Разрезание составного вопроса и доклад найденного поста в пятёрку."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from .search import SearchHit

SPLIT_SYSTEM = """Ты готовишь поисковые запросы по одному вопросу.
Если в вопросе одна история, даже с несколькими числами или признаками, верни один элемент — вопрос дословно.
Если в вопросе несколько разных событий, мест или тем, верни отдельную короткую фразу на каждое. Сохрани имена, места и даты из вопроса.
Не отвечай на вопрос.
Верни строго один JSON-объект без markdown: {"parts": ["...", "..."]}"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError(f"no json in model output: {text[:300]}")
    return json.loads(match.group(0))


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def split_question(
    question: str,
    *,
    model: str,
    base_url: str,
    temperature: float = 0.0,
) -> list[str]:
    """Список частей. Одна история — список из одного исходного вопроса."""
    client = OpenAI(base_url=base_url, api_key="lm-studio")
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=300,
        messages=[
            {"role": "system", "content": SPLIT_SYSTEM},
            {"role": "user", "content": question},
        ],
    )
    raw = resp.choices[0].message.content or ""
    parsed = _extract_json(raw)
    raw_parts = parsed.get("parts")
    if isinstance(raw_parts, str):
        raw_parts = [raw_parts]
    if not isinstance(raw_parts, list):
        return [_clean(question)]
    parts: list[str] = []
    for item in raw_parts:
        part = _clean(str(item))
        if part and part not in parts:
            parts.append(part)
        if len(parts) == 5:
            break
    return parts or [_clean(question)]


def part_queries(question: str, parts: list[str]) -> list[str]:
    """Фразы, по которым ищем дополнительно. Пусто, если модель не разрезала вопрос."""
    cleaned: list[str] = []
    for part in parts:
        text = _clean(part)
        if text and text not in cleaned:
            cleaned.append(text)
    if len(cleaned) < 2:
        return []
    whole = _clean(question)
    return [part for part in cleaned if part != whole]


def _rerank(hits: list[SearchHit], limit: int) -> list[SearchHit]:
    ranked: list[SearchHit] = []
    for rank, hit in enumerate(hits[:limit], start=1):
        ranked.append(
            SearchHit(
                doc_id=hit.doc_id,
                score=hit.score,
                rank=rank,
                text=hit.text,
                source=hit.source,
            )
        )
    return ranked


def inject_part_hits(
    base: list[SearchHit],
    extras: list[SearchHit],
    *,
    top_k: int,
    limit: int,
    place: str,
) -> list[SearchHit]:
    """overwrite — хвост пятёрки. top — новые посты выше исходного списка."""
    if not extras:
        return base[:limit]
    if place == "top":
        front_ids = {hit.doc_id for hit in extras}
        rest = [hit for hit in base if hit.doc_id not in front_ids]
        return _rerank(list(extras) + rest, limit)
    if place != "overwrite":
        raise ValueError(f"unknown split_place: {place}")

    extra_ids = {hit.doc_id for hit in extras}
    head: list[SearchHit] = []
    for hit in base:
        if hit.doc_id in extra_ids:
            continue
        head.append(hit)
        if len(head) == top_k:
            break
    n = min(len(extras), top_k)
    kept = head[: top_k - n]
    new_top = kept + list(extras[:n])
    displaced = head[top_k - n :]
    used = {hit.doc_id for hit in new_top + displaced}
    rest = [hit for hit in base if hit.doc_id not in used]
    return _rerank(new_top + displaced + rest, limit)


def pick_new_hits(base: list[SearchHit], part_hits: list[list[SearchHit]], *, top_k: int) -> list[SearchHit]:
    """По одному лучшему посту каждой части, которого ещё нет в пятёрке целого вопроса."""
    occupied = {hit.doc_id for hit in base[:top_k]}
    picked: list[SearchHit] = []
    seen = set(occupied)
    for hits in part_hits:
        for hit in hits:
            if hit.doc_id in seen:
                continue
            picked.append(hit)
            seen.add(hit.doc_id)
            break
    return picked

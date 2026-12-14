"""Генерация ответа через LM Studio (OpenAI-совместимый API)."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from .config import DEFAULT_SYSTEM_PROMPT
from .search import SearchHit


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"no json in model output: {text[:300]}")
    return json.loads(m.group(0))


def generate_answer(
    question: str,
    hits: list[SearchHit],
    *,
    model: str,
    base_url: str = "http://127.0.0.1:1234/v1",
    temperature: float = 0.0,
    top_k: int = 5,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    prompt = DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt
    context_hits = hits[:top_k]
    blocks = []
    allowed = []
    for h in context_hits:
        allowed.append(h.doc_id)
        blocks.append(f"[{h.doc_id}] source={h.source}\n{h.text}")
    user = (
        f"Вопрос: {question}\n\n"
        f"Сообщения:\n\n" + "\n\n---\n\n".join(blocks) + "\n\n"
        "Верни JSON."
    )

    client = OpenAI(base_url=base_url, api_key="lm-studio")
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user},
        ],
    )
    raw = resp.choices[0].message.content or ""
    parsed = _extract_json(raw)

    status = parsed.get("status") or "answered"
    answer = str(parsed.get("answer") or "").strip()
    source_ids = [s for s in (parsed.get("source_ids") or []) if s in allowed][:5]
    retrieved_ids = allowed[:5]

    if status not in {"answered", "not_found"}:
        status = "answered" if source_ids else "not_found"
    if status == "not_found":
        source_ids = []
        if not answer:
            answer = "В переданных сообщениях нет сведений для ответа."

    return {
        "status": status,
        "answer": answer,
        "source_ids": source_ids,
        "retrieved_ids": retrieved_ids,
        "raw_model": raw,
    }

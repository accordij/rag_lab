"""Загрузка jsonl-данных задания."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_answers_by_id(path: str | Path) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in load_jsonl(path)}


def load_eval_set(
    data_dir: str | Path,
    experiments_dir: str | Path,
    mode: str = "small",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """small — все вопросы задания. full — они же плюс наши доп. вопросы."""
    data_dir = Path(data_dir)
    experiments_dir = Path(experiments_dir)
    questions = load_jsonl(data_dir / "questions_open.jsonl")
    answers = load_answers_by_id(data_dir / "answers_open.jsonl")
    if mode == "small":
        return questions, answers
    if mode == "full":
        extra_q = load_jsonl(experiments_dir / "questions_extra.jsonl")
        extra_a = load_answers_by_id(experiments_dir / "answers_extra.jsonl")
        # официальные id не перетираем
        clash = set(answers) & set(extra_a)
        if clash:
            raise ValueError(f"extra ids clash with official: {sorted(clash)}")
        return questions + extra_q, {**answers, **extra_a}
    raise ValueError(f"unknown mode: {mode}")

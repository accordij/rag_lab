"""Один вопрос или набор для ноутбука 07. Журнал и predictions.jsonl не трогает."""

from __future__ import annotations

import html
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from .config import RunConfig
from .eval import best_gold_rank, recall_at_k, summarize_run
from .generate import generate_answer
from .load_data import load_eval_set, load_jsonl
from .run import make_searcher

PROBLEM_LABELS = {"модель", "поиск", "поиск + модель", "часть", "ложный ответ", "сбой"}

_CACHE: dict[tuple, tuple[list[dict[str, Any]], Any]] = {}


@dataclass
class Bundle:
    cfg: RunConfig
    searcher: Any
    docs_by_id: dict[str, dict[str, Any]]


def prepare(cfg: RunConfig) -> Bundle:
    """Поднимает поиск. Повтор с теми же настройками берёт уже построенный индекс."""
    key = (
        cfg.search,
        cfg.embed_model,
        cfg.embed_backend,
        cfg.doc_prefix or "",
        cfg.query_prefix or "",
        float(cfg.bm25_weight),
        str(cfg.root),
    )
    if key not in _CACHE:
        docs = load_jsonl(cfg.root / "corpus.jsonl")
        if cfg.search == "bm25":
            print(f"строю поиск по словам, документов {len(docs)}", flush=True)
        else:
            print(f"строю поиск {cfg.search}: {cfg.embed_model}, документов {len(docs)}", flush=True)
        _CACHE[key] = (docs, make_searcher(docs, cfg))
    else:
        docs, _searcher = _CACHE[key]
        if cfg.search == "bm25":
            print(f"поиск по словам уже в памяти, документов {len(docs)}", flush=True)
        else:
            print(f"поиск уже в памяти: {cfg.search}, {cfg.embed_model}", flush=True)
    docs, searcher = _CACHE[key]
    return Bundle(
        cfg=cfg,
        searcher=searcher,
        docs_by_id={doc["doc_id"]: doc for doc in docs},
    )


def judge(
    *,
    gold_status: str | None,
    pred_status: str,
    gold_ids: list[str],
    ranks: dict[str, int | None],
    top_k: int,
    source_ids: list[str],
) -> tuple[str, str, list[str]]:
    """Метка, короткая причина, источники не из эталона."""
    extra = [doc_id for doc_id in source_ids if doc_id not in set(gold_ids)]
    extra_note = ("Лишний источник, его нет в эталоне: " + ", ".join(extra)) if extra else ""
    if gold_status is None:
        return "свой вопрос", "Эталона нет, долю и ранг не считаю.", []
    if pred_status == "error":
        return "сбой", "Модель не вернула разбор, который можно прочитать.", extra
    if gold_status == "not_found":
        if pred_status == "not_found":
            return "отказ верный", "", extra
        return "ложный ответ", "В эталоне ответа нет, модель всё равно ответила.", extra
    if not gold_ids:
        return "сбой", "У эталона нет doc_id.", extra

    in_window = [doc_id for doc_id in gold_ids if (ranks.get(doc_id) or 10**9) <= top_k]
    missing = [doc_id for doc_id in gold_ids if doc_id not in in_window]
    if missing and not in_window and pred_status == "not_found":
        return "поиск", "Ни одного эталона в окне модели, отказ от этого ожидаем.", extra
    if missing and not in_window and pred_status == "answered":
        return "поиск", "В окне не было эталона, модель ответила по другим постам. " + extra_note, extra
    if missing and in_window and pred_status == "not_found":
        note = "Часть эталонов модель видела, но отказалась отвечать целиком."
        return "поиск + модель", _join(note, extra_note), extra
    if missing and pred_status == "answered":
        note = "Ответ есть, но не все эталоны попали в окно."
        return "часть", _join(note, extra_note), extra
    if not missing and pred_status == "not_found":
        return "модель", _join("Эталоны уже в окне, модель ответила отказом.", extra_note), extra
    if extra:
        return "ок", extra_note, extra
    return "ок", "", extra


def report_one(
    bundle: Bundle,
    question_id: str,
    question_text: str,
    diag_k: int,
) -> tuple[str, Path]:
    text = (question_text or "").strip()
    qid = (question_id or "").strip()
    if text and qid:
        print(f"QUESTION_TEXT задан, {qid} не использую", flush=True)
    if text:
        row = _ask(bundle, {"id": "свой", "question": text}, None, diag_k)
    elif qid:
        question, gold = _find_question(bundle, qid)
        row = _ask(bundle, question, gold, diag_k)
    else:
        raise ValueError("Укажи QUESTION_ID из набора или свой QUESTION_TEXT")
    page = _page(bundle, [row], title=row["id"])
    path = _write(bundle.cfg.root, "last_question.md", page)
    print(f"отчёт: {path}", flush=True)
    return _html_page(bundle, [row], title=row["id"]), path


def report_all(bundle: Bundle, diag_k: int) -> tuple[str, Path]:
    questions, answers = load_eval_set(
        bundle.cfg.root,
        bundle.cfg.root / "experiments",
        bundle.cfg.test_mode,
    )
    rows: list[dict[str, Any]] = []
    total = len(questions)
    t0 = time.perf_counter()
    mem0 = psutil.Process().memory_info().rss
    for i, question in enumerate(questions, 1):
        row = _ask(bundle, question, answers[question["id"]], diag_k, timed=False)
        rows.append(row)
        print(f"[{i}/{total}] {row['id']}: {row['label']} за {row['seconds']} с", flush=True)
    elapsed = time.perf_counter() - t0
    mem = max(mem0, psutil.Process().memory_info().rss) / (1024 * 1024)
    summary = _summary(rows, elapsed, mem)
    page = _page(bundle, rows, title=f"набор {bundle.cfg.test_mode}", summary=summary)
    path = _write(bundle.cfg.root, "last_run.md", page)
    print(f"отчёт: {path}", flush=True)
    _print_summary(summary, rows)
    return _html_page(bundle, rows, title=f"набор {bundle.cfg.test_mode}", summary=summary), path


def _ask(
    bundle: Bundle,
    question: dict[str, Any],
    gold: dict[str, Any] | None,
    diag_k: int,
    *,
    timed: bool = True,
) -> dict[str, Any]:
    cfg = bundle.cfg
    depth = max(int(diag_k), cfg.top_k, cfg.retrieve_k)
    if cfg.top_k < 1:
        raise ValueError("TOP_K должен быть больше нуля")
    proc = psutil.Process()
    mem0 = proc.memory_info().rss
    t0 = time.perf_counter()
    hits = bundle.searcher.search(question["question"], k=depth)
    try:
        gen = generate_answer(
            question["question"],
            hits,
            model=cfg.model,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            system_prompt=cfg.system_prompt,
        )
    except Exception as exc:
        gen = {
            "status": "error",
            "answer": str(exc),
            "source_ids": [],
            "retrieved_ids": [],
            "raw_model": "",
        }
    seconds = time.perf_counter() - t0
    memory_mb = max(mem0, proc.memory_info().rss) / (1024 * 1024)

    ranked = list(enumerate(hits, start=1))
    rank_by_id = {hit.doc_id: rank for rank, hit in ranked}
    gold_ids = list((gold or {}).get("relevant_doc_ids") or [])
    gold_status = None if gold is None else gold.get("status")
    ranks = {doc_id: rank_by_id.get(doc_id) for doc_id in gold_ids}
    label, note, extra = judge(
        gold_status=gold_status,
        pred_status=gen["status"],
        gold_ids=gold_ids,
        ranks=ranks,
        top_k=cfg.top_k,
        source_ids=gen["source_ids"],
    )
    ids_top = [hit.doc_id for rank, hit in ranked if rank <= cfg.top_k]
    ids_retrieve = [hit.doc_id for rank, hit in ranked if rank <= cfg.retrieve_k]
    recall = None if gold is None else recall_at_k(ids_top, gold_ids, k=cfg.top_k)
    best = None if gold is None else best_gold_rank(ids_retrieve, gold_ids)
    sources = set(gen["source_ids"])
    gold_set = set(gold_ids)

    def pack(rank: int, hit: Any) -> dict[str, Any]:
        return {
            "rank": rank,
            "doc_id": hit.doc_id,
            "score": hit.score,
            "source": hit.source,
            "text": hit.text,
            "is_gold": hit.doc_id in gold_set,
            "is_source": hit.doc_id in sources,
        }

    top_hits = [pack(rank, hit) for rank, hit in ranked if rank <= cfg.top_k]
    near_hits = [pack(rank, hit) for rank, hit in ranked if cfg.top_k < rank <= cfg.retrieve_k]
    deep_gold = []
    for doc_id in gold_ids:
        rank = ranks.get(doc_id)
        if rank is not None and rank <= cfg.retrieve_k:
            continue
        doc = bundle.docs_by_id.get(doc_id) or {}
        deep_gold.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "score": next((hit.score for r, hit in ranked if hit.doc_id == doc_id), None),
                "source": doc.get("source") or "",
                "text": doc.get("text") or "",
                "is_gold": True,
                "is_source": False,
            }
        )
    row = {
        "id": question["id"],
        "question": question["question"],
        "status": gen["status"],
        "answer": gen["answer"],
        "source_ids": gen["source_ids"],
        "raw_model": gen.get("raw_model") or "",
        "gold_status": gold_status,
        "gold_answer": None if gold is None else gold.get("answer"),
        "gold_ids": gold_ids,
        "ranks": ranks,
        "label": label,
        "note": note.strip(),
        "extra_ids": extra,
        "seconds": round(seconds, 2),
        "memory_mb": round(memory_mb, 1),
        "recall_at_window": recall,
        "best_rank_in_retrieve": best,
        "depth": depth,
        "top_hits": top_hits,
        "near_hits": near_hits,
        "deep_gold": deep_gold,
    }
    if timed:
        print(
            f"{row['id']}: {row['label']} | {row['seconds']} с | память {row['memory_mb']} МБ",
            flush=True,
        )
    return row


def _find_question(bundle: Bundle, qid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    questions, answers = load_eval_set(
        bundle.cfg.root,
        bundle.cfg.root / "experiments",
        "full",
    )
    for question in questions:
        if question["id"] == qid:
            return question, answers[qid]
    known = ", ".join(question["id"] for question in questions)
    raise KeyError(f"нет вопроса {qid}. В наборе: {known}")


def _summary(rows: list[dict[str, Any]], elapsed: float, memory_mb: float) -> dict[str, Any]:
    packed = [
        {
            "best_gold_rank": row["best_rank_in_retrieve"],
            "recall_at_5": row["recall_at_window"],
            "gold_status": row["gold_status"],
            "pred_status": row["status"],
        }
        for row in rows
    ]
    summary = summarize_run(packed)
    summary["время_сек"] = round(elapsed, 2)
    summary["память_мб"] = round(memory_mb, 1)
    return summary


def _print_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    problems = [row["id"] for row in rows if row["label"] in PROBLEM_LABELS]
    extras = [row["id"] for row in rows if row["extra_ids"] and row["label"] not in PROBLEM_LABELS]
    print(
        "доля эталонов в окне "
        f"{_num(summary.get('mean_recall_at_5'))}, "
        f"средний ранг в RETRIEVE_K {_num(summary.get('mean_best_gold_rank'))}, "
        f"верные отказы {_num(summary.get('not_found_accuracy'))}, "
        f"{summary['время_сек']} с, {summary['память_мб']} МБ",
        flush=True,
    )
    print("разобрать выше: " + (", ".join(problems) if problems else "пустых меток нет"), flush=True)
    if extras:
        print("лишний источник, ответ не помечен ошибкой: " + ", ".join(extras), flush=True)


def _page(
    bundle: Bundle,
    rows: list[dict[str, Any]],
    *,
    title: str,
    summary: dict[str, Any] | None = None,
) -> str:
    cfg = bundle.cfg
    lines = [
        f"# {title}",
        "",
        _settings_md(cfg),
        "",
    ]
    if summary is not None:
        lines.extend([_summary_md(cfg, summary, rows), ""])
    elif rows:
        row = rows[0]
        lines.append(f"{row['label']}. {row['seconds']} с, память процесса {row['memory_mb']} МБ.")
        lines.append("")
    for row in rows:
        lines.append(_question_md(bundle.cfg, row))
    return "\n".join(lines).rstrip() + "\n"


def _html_page(
    bundle: Bundle,
    rows: list[dict[str, Any]],
    *,
    title: str,
    summary: dict[str, Any] | None = None,
) -> str:
    parts = ["<div class='pg'>", f"<h3>{html.escape(title)}</h3>", _settings_html(bundle.cfg)]
    if summary is not None:
        parts.append(_summary_html(bundle.cfg, summary, rows))
        parts.append(_table_html(bundle.cfg, rows))
    elif rows:
        row = rows[0]
        parts.append(
            f"<p><b>{html.escape(row['label'])}</b>. {row['seconds']} с, "
            f"память процесса {row['memory_mb']} МБ.</p>"
        )
    single = summary is None and len(rows) == 1
    for row in rows:
        if single:
            parts.append(_question_body(bundle.cfg, row))
        else:
            parts.append(_question_html(bundle.cfg, row, open_outer=row["label"] in PROBLEM_LABELS))
    parts.append("</div>")
    return "\n".join(parts)


def _settings_md(cfg: RunConfig) -> str:
    embed = "не используется" if cfg.search == "bm25" else f"{cfg.embed_model} ({cfg.embed_backend})"
    return "\n".join(
        [
            f"- поиск: {cfg.search}",
            f"- эмбеддер: {embed}",
            f"- чат: {cfg.model}",
            f"- окно модели TOP_K: {cfg.top_k}",
            f"- соседнее окно RETRIEVE_K: {cfg.retrieve_k}",
            f"- температура: {cfg.temperature}",
            f"- вес слов: {cfg.bm25_weight}" if cfg.search == "hybrid" else "- вес слов: не используется",
            f"- набор: {cfg.test_mode}",
        ]
    )


def _settings_html(cfg: RunConfig) -> str:
    return "<p>" + "<br>".join(html.escape(line[2:]) for line in _settings_md(cfg).splitlines()) + "</p>"


def _summary_md(cfg: RunConfig, summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    problems = [row["id"] for row in rows if row["label"] in PROBLEM_LABELS]
    extras = [row["id"] for row in rows if row["extra_ids"] and row["label"] not in PROBLEM_LABELS]
    lines = [
        f"Доля эталонов в окне из {cfg.top_k} постов: {_num(summary.get('mean_recall_at_5'))}.",
        f"Средний лучший ранг внутри RETRIEVE_K={cfg.retrieve_k}: {_num(summary.get('mean_best_gold_rank'))}. "
        "Эталон глубже этого окна в среднее не входит, как в журнале.",
        f"Верные отказы: {_num(summary.get('not_found_accuracy'))} из {summary.get('not_found_n')}.",
        f"Время {summary['время_сек']} с, память процесса {summary['память_мб']} МБ. Веса моделей в LM Studio сюда не входят.",
        "Разобрать в ячейке одного вопроса: " + (", ".join(problems) if problems else "пустых меток нет") + ".",
    ]
    if extras:
        lines.append("Лишний источник, ответ не помечен ошибкой: " + ", ".join(extras) + ".")
    if cfg.top_k == 5:
        lines.append("TOP_K равен 5, поэтому доля в окне — та же величина, что recall@5 в журнале.")
    return "\n".join(lines)


def _summary_html(cfg: RunConfig, summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    body = "".join(f"<p>{html.escape(line)}</p>" for line in _summary_md(cfg, summary, rows).splitlines())
    return body


def _table_html(cfg: RunConfig, rows: list[dict[str, Any]]) -> str:
    head = (
        "<table><thead><tr>"
        "<th>id</th><th>метка</th><th>статус</th><th>эталон</th>"
        "<th>в окне</th><th>ранг в RETRIEVE_K</th><th>с</th><th>ответ</th>"
        "</tr></thead><tbody>"
    )
    body = []
    for row in rows:
        gold_n = len(row["gold_ids"])
        if not gold_n:
            frac = "—"
        else:
            hit = sum(1 for doc_id in row["gold_ids"] if (row["ranks"].get(doc_id) or 10**9) <= cfg.top_k)
            frac = f"{hit}/{gold_n}"
        rank = "—" if row["best_rank_in_retrieve"] is None else str(row["best_rank_in_retrieve"])
        gold_status = row["gold_status"] or "—"
        body.append(
            "<tr>"
            f"<td>{html.escape(row['id'])}</td>"
            f"<td>{html.escape(row['label'])}</td>"
            f"<td>{html.escape(row['status'])}</td>"
            f"<td>{html.escape(str(gold_status))}</td>"
            f"<td>{frac}</td>"
            f"<td>{rank}</td>"
            f"<td>{row['seconds']}</td>"
            f"<td>{html.escape(_short(row['answer'], 140))}</td>"
            "</tr>"
        )
    return head + "".join(body) + "</tbody></table>"


def _question_body(cfg: RunConfig, row: dict[str, Any]) -> str:
    gold_lines = _gold_lines(cfg, row)
    bits = [
        f"<p><b>Вопрос.</b> {html.escape(row['question'])}</p>",
        f"<p><b>Ответ ({html.escape(row['status'])}).</b> {html.escape(row['answer'] or '—')}</p>",
    ]
    if row["gold_status"] is not None:
        bits.append(
            f"<p><b>Эталон ({html.escape(str(row['gold_status']))}).</b> "
            f"{html.escape(row['gold_answer'] or '—')}</p>"
        )
    if gold_lines:
        bits.append("<ul>" + "".join(f"<li>{html.escape(line)}</li>" for line in gold_lines) + "</ul>")
    if row["note"]:
        bits.append(f"<p>{html.escape(row['note'])}</p>")
    bits.append("<p><b>Модель видела эти посты.</b></p>")
    bits.append(_posts_html(row["top_hits"]))
    if row["near_hits"]:
        bits.append(
            f"<p><b>Места {cfg.top_k + 1}–{cfg.retrieve_k}.</b> "
            "Их в промпт не клали. Здесь видно, кто стоял сразу за окном.</p>"
        )
        bits.append(_posts_html(row["near_hits"]))
    if row["deep_gold"]:
        bits.append("<p><b>Эталон ещё глубже.</b> Текст из корпуса, не из промпта.</p>")
        bits.append(_posts_html(row["deep_gold"]))
    if row["raw_model"]:
        bits.append(_details("Сырой ответ модели", f"<pre>{html.escape(row['raw_model'])}</pre>", open_=False))
    return "".join(bits)


def _question_html(cfg: RunConfig, row: dict[str, Any], *, open_outer: bool) -> str:
    summary = f"{row['id']} · {row['label']}"
    return _details(summary, _question_body(cfg, row), open_=open_outer)


def _question_md(cfg: RunConfig, row: dict[str, Any]) -> str:
    lines = [
        f"## {row['id']} · {row['label']}",
        "",
        f"Вопрос: {row['question']}",
        "",
        f"Ответ ({row['status']}): {row['answer'] or '—'}",
        "",
    ]
    if row["gold_status"] is not None:
        lines.extend([f"Эталон ({row['gold_status']}): {row['gold_answer'] or '—'}", ""])
    for line in _gold_lines(cfg, row):
        lines.append(f"- {line}")
    if row["note"]:
        lines.extend(["", row["note"]])
    lines.extend(["", "### Модель видела эти посты", ""])
    lines.append(_posts_md(row["top_hits"]))
    if row["near_hits"]:
        lines.extend(["", f"### Места {cfg.top_k + 1}–{cfg.retrieve_k}, в промпт не входили", ""])
        lines.append(_posts_md(row["near_hits"]))
    if row["deep_gold"]:
        lines.extend(["", "### Эталон ещё глубже, текст из корпуса", ""])
        lines.append(_posts_md(row["deep_gold"]))
    if row["raw_model"]:
        lines.extend(["", "### Сырой ответ модели", "", _fence(row["raw_model"])])
    return "\n".join(lines)


def _gold_lines(cfg: RunConfig, row: dict[str, Any]) -> list[str]:
    lines = []
    for doc_id in row["gold_ids"]:
        rank = row["ranks"].get(doc_id)
        if rank is None:
            where = f"глубже {row['depth']}"
        elif rank <= cfg.top_k:
            where = f"место {rank}, модель видела"
        elif rank <= cfg.retrieve_k:
            where = f"место {rank}, сразу за окном"
        else:
            where = f"место {rank}, глубже соседнего окна"
        lines.append(f"{doc_id}: {where}")
    return lines


def _posts_html(posts: list[dict[str, Any]]) -> str:
    blocks = []
    for post in posts:
        blocks.append(_details(_post_title(post), f"<pre>{html.escape(post['text'])}</pre>", open_=False))
    return "".join(blocks) if blocks else "<p>Пусто.</p>"


def _posts_md(posts: list[dict[str, Any]]) -> str:
    if not posts:
        return "Пусто.\n"
    chunks = []
    for post in posts:
        score = "—" if post["score"] is None else f"{post['score']:.3f}"
        rank = "глубже диагностики" if post["rank"] is None else str(post["rank"])
        chunks.append(
            f"#### {rank}. {post['doc_id']} · {post['source']} · балл {score}\n\n{_fence(post['text'])}"
        )
    return "\n".join(chunks)


def _post_title(post: dict[str, Any]) -> str:
    marks = []
    if post["is_gold"]:
        marks.append("эталон")
    if post["is_source"]:
        marks.append("источник ответа")
    badge = (" · " + ", ".join(marks)) if marks else ""
    score = "—" if post["score"] is None else f"{post['score']:.3f}"
    rank = "вне диагностики" if post["rank"] is None else str(post["rank"])
    source = f" · {post['source']}" if post["source"] else ""
    return f"{rank}. {post['doc_id']}{source} · {score}{badge}"


def _details(summary: str, body: str, *, open_: bool) -> str:
    opened = " open" if open_ else ""
    return f"<details{opened}><summary>{html.escape(summary)}</summary>{body}</details>"


def _write(root: Path, name: str, text: str) -> Path:
    out = root / "outputs" / "playground"
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    path.write_text(text, encoding="utf-8")
    return path


def _short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text or "—"
    return text[: limit - 1] + "…"


def _num(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _join(left: str, right: str) -> str:
    return f"{left} {right}".strip()


def _fence(text: str) -> str:
    ticks = 3
    while "`" * ticks in text:
        ticks += 1
    mark = "`" * ticks
    return f"{mark}\n{text}\n{mark}\n"

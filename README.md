# Sol Panel — RAG по корпусу сообщений

MVP (v1): поиск BM25 + локальная генерация через LM Studio (Gemma).

## Быстрый старт

```bash
conda activate rag_lab
# LM Studio должен слушать http://127.0.0.1:1234, модель google/gemma-4-e4b
python solve.py --corpus RAG_task/corpus.jsonl --questions RAG_task/questions_open.jsonl --out outputs/predictions.jsonl
```

## Ноутбуки

- `notebooks/00_deploy_check.ipynb` — проверка окружения
- `notebooks/01_mvp_rag.ipynb` — прогон MVP (`small` = 12 вопросов задания, `full` = + доп. вопросы)

## Журнал

`experiments/journal.csv` — сводка прогонов. Что меняли кодируем в `run_id`.

Подробные решения: `docs/заметки_для_защиты.md`.

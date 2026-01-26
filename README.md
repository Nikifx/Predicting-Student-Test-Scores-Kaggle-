# Predict students' test scores — Kaggle solution

Репозиторий содержит решение для соревнования «Predict students' test scores»:
- Две модели: **CatBoost** и **PyTorch MLP (tabular with embeddings)**.
- Генерация трёх файлов: `submission_catboost.csv`, `submission_nn.csv`, `submission_blend.csv`.

## Структура
- `solution.py` — основной скрипт / адаптированный ноутбук.
- `notebook.ipynb` — ноутбук с ячейками для запуска в Kaggle.
- `requirements.txt` — зависимости.
- `.github/workflows/ci.yml` — CI workflow для smoke-run.

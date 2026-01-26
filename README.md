# Student Test Scores — Baseline (CatBoost + Tabular NN)

This repository contains a reproducible baseline for predicting students' test scores using:
- **CatBoost** (gradient boosting)  
- **PyTorch Tabular NN** (embeddings for categorical features + MLP)

Quickstart:
1. Put `train.csv` and `test.csv` into `data/raw/`.
2. Create virtualenv and install deps:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   pip install -e .
   ```
3. Run:
   ```bash
   python scripts/train_all.py --data_dir data/raw --output_dir outputs/run_001
   ```
Outputs: OOF metrics, three submission CSVs:
- submission_catboost.csv
- submission_nn.csv
- submission_blend.csv

See `docs/MODELS.md` for model details.

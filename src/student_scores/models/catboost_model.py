from typing import List
import pandas as pd, numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import KFold
from ..metrics import rmse
import os

def train_catboost_cv(train: pd.DataFrame, test: pd.DataFrame, features: List[str], target: str, cat_cols: List[str], out_dir: str, n_splits=5):
    oof = np.zeros(len(train))
    preds = np.zeros(len(test))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(kf.split(train)):
        X_tr = train.iloc[tr_idx][features]
        y_tr = train.iloc[tr_idx][target]
        X_va = train.iloc[va_idx][features]
        y_va = train.iloc[va_idx][target]
        model = CatBoostRegressor(
            iterations=1000, learning_rate=0.03, depth=6, verbose=100,
            early_stopping_rounds=100, random_seed=42
        )
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_cols, use_best_model=True)
        oof[va_idx] = model.predict(X_va)
        preds += model.predict(test[features]) / n_splits
    metric = rmse(train[target].values, oof)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"oof": oof}).to_csv(os.path.join(out_dir, "oof_catboost.csv"), index=False)
    return preds, metric

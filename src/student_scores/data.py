import pandas as pd
from pathlib import Path
from typing import Tuple, List

def load_train_test(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    return train, test

def infer_target(train: pd.DataFrame, test: pd.DataFrame, id_col: str = "id"):
    # target is column present in train but not in test (excluding id)
    train_cols = set(train.columns) - {id_col}
    test_cols = set(test.columns) - {id_col}
    candidates = list(train_cols - test_cols)
    if len(candidates) == 0:
        raise ValueError("Could not infer target column automatically. Pass --target.")
    if len(candidates) > 1:
        # pick first candidate
        return candidates[0]
    return candidates[0]

def detect_cat_num_cols(df):
    cat = [c for c in df.columns if df[c].dtype == "object"]
    num = [c for c in df.columns if c not in cat]
    return cat, num

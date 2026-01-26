import os, json
from .data import load_train_test, infer_target, detect_cat_num_cols
from .models.catboost_model import train_catboost_cv
from .models.nn_model import train_nn_cv

def run_train_all(data_dir, output_dir, target=None):
    train, test = load_train_test(data_dir)
    if target is None:
        target = infer_target(train, test)
    id_col = "id" if "id" in test.columns else test.columns[0]
    # pick features: drop id and target
    features = [c for c in train.columns if c not in {id_col, target}]
    cat_cols, num_cols = detect_cat_num_cols(train[features])
    print("Target:", target)
    print("Cat cols:", cat_cols)
    print("Num cols:", num_cols)
    cb_preds, cb_rmse = train_catboost_cv(train, test, features, target, cat_cols, output_dir)
    nn_preds, nn_rmse = train_nn_cv(train, test, features, target, cat_cols, num_cols, output_dir)
    import numpy as np, pandas as pd
    # save submissions
    sub_cb = pd.DataFrame({id_col: test[id_col], target: cb_preds})
    sub_nn = pd.DataFrame({id_col: test[id_col], target: nn_preds})
    sub_blend = pd.DataFrame({id_col: test[id_col], target: 0.5*cb_preds + 0.5*nn_preds})
    os.makedirs(output_dir, exist_ok=True)
    sub_cb.to_csv(os.path.join(output_dir, "submission_catboost.csv"), index=False)
    sub_nn.to_csv(os.path.join(output_dir, "submission_nn.csv"), index=False)
    sub_blend.to_csv(os.path.join(output_dir, "submission_blend.csv"), index=False)
    metrics = {"catboost_rmse": cb_rmse, "nn_rmse": nn_rmse}
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Done. Metrics:", metrics)

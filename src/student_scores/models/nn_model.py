import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from ..metrics import rmse
import os

class TabDataset(Dataset):
    def __init__(self, x_num, x_cat, y=None):
        self.x_num = x_num.astype('float32') if x_num is not None else None
        self.x_cat = x_cat.astype('int64') if x_cat is not None else None
        self.y = y.astype('float32') if y is not None else None

    def __len__(self): return len(self.x_num) if self.x_num is not None else len(self.x_cat)
    def __getitem__(self, idx):
        if self.y is None:
            return self.x_num[idx], self.x_cat[idx]
        return self.x_num[idx], self.x_cat[idx], self.y[idx]

class SimpleTabNet(nn.Module):
    def __init__(self, n_num, cat_uniques, emb_dim=8, hidden=[128,64], dropout=0.2):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v, min(50, emb_dim)) for v in cat_uniques]) if len(cat_uniques)>0 else None
        emb_out = sum([min(50, emb_dim) for v in cat_uniques]) if len(cat_uniques)>0 else 0
        self.n_num = n_num
        in_dim = emb_out + (n_num if n_num>0 else 0)
        layers = []
        last = in_dim
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last,1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num, x_cat):
        if x_num is None:
            num_out = torch.zeros((x_cat.size(0),0), device=x_cat.device)
        else:
            num_out = x_num
        if self.embs is None:
            emb_out = torch.zeros((x_cat.size(0),0), device=x_cat.device)
        else:
            embs = [emb(x_cat[:,i]) for i,emb in enumerate(self.embs)]
            emb_out = torch.cat(embs, dim=1)
        x = torch.cat([num_out, emb_out], dim=1)
        return self.mlp(x).squeeze(1)

@torch.no_grad()
def predict_nn(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        # batch may be (x_num, x_cat) or (x_num, x_cat, y)
        if isinstance(batch, (list,tuple)) and len(batch) >= 2:
            x_num, x_cat = batch[0], batch[1]
        else:
            raise ValueError("Unexpected batch format")
        x_num = x_num.to(device)
        x_cat = x_cat.to(device)
        out = model(x_num, x_cat).detach().cpu().numpy()
        preds.append(out)
    return np.concatenate(preds)

def train_nn_cv(train: pd.DataFrame, test: pd.DataFrame, features, target, cat_cols, num_cols, out_dir, n_splits=5, batch_size=256, epochs=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"
    X_test_num = test[num_cols].fillna(0).values.astype('float32') if len(num_cols)>0 else None
    X_test_cat = None
    cat_uniques = []
    if len(cat_cols)>0:
        X_test_cat = test[cat_cols].fillna("__NA__")
        for c in cat_cols:
            cat_map = {v:i for i,v in enumerate(pd.concat([train[c], test[c]]).fillna("__NA__").unique())}
            train[c] = train[c].fillna("__NA__").map(cat_map)
            test[c] = test[c].fillna("__NA__").map(cat_map)
            cat_uniques.append(len(cat_map))
        X_test_cat = test[cat_cols].values.astype('int64')
    preds = np.zeros(len(test))
    oof = np.zeros(len(train))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(kf.split(train)):
        tr, va = train.iloc[tr_idx].copy(), train.iloc[va_idx].copy()
        scaler = StandardScaler()
        X_tr_num = scaler.fit_transform(tr[num_cols].fillna(0).values) if len(num_cols)>0 else None
        X_va_num = scaler.transform(va[num_cols].fillna(0).values) if len(num_cols)>0 else None
        X_tr_cat = tr[cat_cols].values.astype('int64') if len(cat_cols)>0 else None
        X_va_cat = va[cat_cols].values.astype('int64') if len(cat_cols)>0 else None
        y_tr = tr[target].values
        y_va = va[target].values
        train_ds = TabDataset(X_tr_num, X_tr_cat, y_tr)
        valid_ds = TabDataset(X_va_num, X_va_cat, y_va)
        test_ds = TabDataset(X_test_num, X_test_cat, None)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
        valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
        model = SimpleTabNet(n_num=X_tr_num.shape[1] if X_tr_num is not None else 0, cat_uniques=cat_uniques).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        best_va = 1e9
        for ep in range(epochs):
            model.train()
            for xb_num, xb_cat, yb in train_loader:
                xb_num = xb_num.to(device)
                xb_cat = xb_cat.to(device)
                yb = yb.to(device)
                opt.zero_grad()
                out = model(xb_num, xb_cat)
                loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
            va_pred = predict_nn(model, valid_loader, device)
            va_score = rmse(y_va, va_pred)
            if va_score < best_va:
                best_va = va_score
                torch.save(model.state_dict(), os.path.join(out_dir, f"nn_fold{fold}.pth"))
        oof[va_idx] = predict_nn(model, valid_loader, device)
        preds += predict_nn(model, test_loader, device) / n_splits
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"oof": oof}).to_csv(os.path.join(out_dir, "oof_nn.csv"), index=False)
    return preds, float(rmse(train[target].values, oof))

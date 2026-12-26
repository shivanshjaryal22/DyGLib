import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve


def load_data(data_path: str | None, label_col: str, synthetic: bool = False):
    if synthetic:
        rng = np.random.default_rng(42)
        n_normal, n_attack, n_feat = 2000, 400, 16
        X_norm = rng.normal(0.0, 1.0, size=(n_normal, n_feat)).astype(np.float32)
        X_atk = rng.normal(2.5, 1.5, size=(n_attack, n_feat)).astype(np.float32)
        X = np.vstack([X_norm, X_atk])
        y = np.concatenate([np.zeros(n_normal), np.ones(n_attack)]).astype(np.int64)
        idx = rng.permutation(len(y))
        X, y = X[idx], y[idx]
    else:
        if data_path is None or not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        if data_path.endswith(".csv"):
            df = pd.read_csv(data_path)
            if label_col not in df.columns:
                raise ValueError(f"Label column '{label_col}' not found in {list(df.columns)}")
            y = df[label_col].astype(np.int64).values
            X = df.drop(columns=[label_col]).select_dtypes(include=[np.number]).fillna(0.0).values.astype(np.float32)
        else:
            raise ValueError("Currently expects a .csv file (update loader once Yaksh confirms exact .npy schema).")

    # Chronological-style 70 / 30 split (fit only on benign rows in train)
    split = int(0.7 * len(X))
    X_train_all, y_train_all = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    X_train_benign = X_train_all[y_train_all == 0]
    scaler = StandardScaler()
    X_train_benign = scaler.fit_transform(X_train_benign)
    X_test = scaler.transform(X_test)
    return X_train_benign, X_test, y_test


def evaluate_scores(y_true: np.ndarray, anomaly_scores: np.ndarray):
    ap = float(average_precision_score(y_true, anomaly_scores))
    roc = float(roc_auc_score(y_true, anomaly_scores))
    # Fixed 95th percentile threshold
    thresh = np.percentile(anomaly_scores, 95)
    preds = (anomaly_scores >= thresh).astype(np.int64)
    f1_p95 = float(f1_score(y_true, preds, zero_division=0))
    # Best F1 across PR curve
    prec, rec, thresholds = precision_recall_curve(y_true, anomaly_scores)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.argmax(f1s))
    return {
        "average_precision": ap,
        "roc_auc": roc,
        "f1_p95": f1_p95,
        "best_f1": float(f1s[best_idx]),
        "best_thresh": float(thresholds[best_idx]),
    }


class Autoencoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        h1 = max(8, in_dim // 2)
        h2 = max(4, in_dim // 4)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, in_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def run_autoencoder(X_train, X_test, epochs=20, batch_size=256, lr=1e-3):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(X_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), bx)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X_test, dtype=torch.float32, device=device)
        recon = model(xt)
        err = ((xt - recon) ** 2).mean(dim=1).cpu().numpy()
    return err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--dataset_name", type=str, default="synthetic")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--ae_epochs", type=int, default=20)
    args = parser.parse_args()

    X_train, X_test, y_test = load_data(args.data_path, args.label_col, args.synthetic)
    results = {"dataset": args.dataset_name, "n_train_benign": int(len(X_train)), "n_test": int(len(X_test)), "models": {}}

    # 1. Isolation Forest
    t0 = time.time()
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    iso.fit(X_train)
    iso_scores = -iso.decision_function(X_test)
    results["models"]["IsolationForest"] = {**evaluate_scores(y_test, iso_scores), "seconds": round(time.time() - t0, 2)}

    # 2. One-Class SVM
    t0 = time.time()
    sub = X_train[:10000] if len(X_train) > 10000 else X_train
    ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    ocsvm.fit(sub)
    svm_scores = -ocsvm.decision_function(X_test)
    results["models"]["OneClassSVM"] = {**evaluate_scores(y_test, svm_scores), "seconds": round(time.time() - t0, 2)}

    # 3. PyTorch Autoencoder
    t0 = time.time()
    ae_scores = run_autoencoder(X_train, X_test, epochs=args.ae_epochs)
    results["models"]["Autoencoder"] = {**evaluate_scores(y_test, ae_scores), "seconds": round(time.time() - t0, 2)}

    out_file = f"results/classical/{args.dataset_name}_baselines.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()

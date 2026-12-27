import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve


class DeepSVDDHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


def init_center(model, X_tensor, device, eps=0.1):
    model.eval()
    with torch.no_grad():
        z = model(X_tensor.to(device))
        c = z.mean(dim=0)
        c[(abs(c) < eps) & (c < 0)] = -eps
        c[(abs(c) < eps) & (c >= 0)] = eps
    return c


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray):
    ap = float(average_precision_score(y_true, scores))
    roc = float(roc_auc_score(y_true, scores))
    thresh = np.percentile(scores, 95)
    f1_p95 = float(f1_score(y_true, (scores >= thresh).astype(np.int64), zero_division=0))
    prec, rec, thresholds = precision_recall_curve(y_true, scores)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.argmax(f1s))
    return {
        "average_precision": ap,
        "roc_auc": roc,
        "f1_p95": f1_p95,
        "best_f1": float(f1s[best_idx]),
        "best_thresh": float(thresholds[best_idx]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="synthetic")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--embeddings_path", type=str, default=None, help="Path to .npz with X_train, X_test, y_test")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    if args.synthetic or args.embeddings_path is None:
        rng = np.random.default_rng(42)
        n_norm, n_atk, dim = 2000, 400, 172  # 172 matches default TGN node embedding dim
        X_train = rng.normal(0.0, 1.0, size=(1400, dim)).astype(np.float32)
        X_test_norm = rng.normal(0.0, 1.0, size=(600, dim)).astype(np.float32)
        X_test_atk = rng.normal(1.2, 1.5, size=(n_atk, dim)).astype(np.float32)
        X_test = np.vstack([X_test_norm, X_test_atk])
        y_test = np.concatenate([np.zeros(len(X_test_norm)), np.ones(len(X_test_atk))]).astype(np.int64)
    else:
        data = np.load(args.embeddings_path)
        X_train = data["X_train"].astype(np.float32)
        X_test = data["X_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64)

    model = DeepSVDDHead(in_dim=X_train.shape[1]).to(device)
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    c = init_center(model, X_tr_t, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
    model.train()
    for _ in range(args.epochs):
        perm = torch.randperm(len(X_tr_t))
        for i in range(0, len(X_tr_t), args.batch_size):
            batch = X_tr_t[perm[i:i + args.batch_size]].to(device)
            optimizer.zero_grad()
            z = model(batch)
            loss = torch.mean(torch.sum((z - c) ** 2, dim=1))
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        zt = model(torch.tensor(X_test, dtype=torch.float32, device=device))
        scores = torch.sum((zt - c) ** 2, dim=1).cpu().numpy()

    metrics = evaluate_scores(y_test, scores)
    results = {
        "model": "TGN-SVDD",
        "dataset": args.dataset_name,
        "n_train_benign": int(len(X_train)),
        "n_test": int(len(X_test)),
        "seconds": round(time.time() - t0, 2),
        **metrics,
    }

    out_file = f"results/tgn_svdd/{args.dataset_name}_tgn_svdd.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()

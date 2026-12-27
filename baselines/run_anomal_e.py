import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler


class AnomalEEncoder(nn.Module):
    def __init__(self, in_edge_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.lin = nn.Linear(in_edge_dim * 2, hidden_dim)

    def forward(self, edge_attr, src_idx, dst_idx, num_nodes):
        node_sum = torch.zeros(num_nodes, edge_attr.size(1), device=edge_attr.device)
        node_cnt = torch.zeros(num_nodes, 1, device=edge_attr.device)
        node_sum.index_add_(0, src_idx, edge_attr)
        node_sum.index_add_(0, dst_idx, edge_attr)
        node_cnt.index_add_(0, src_idx, torch.ones(src_idx.size(0), 1, device=edge_attr.device))
        node_cnt.index_add_(0, dst_idx, torch.ones(dst_idx.size(0), 1, device=edge_attr.device))
        node_feat = node_sum / torch.clamp(node_cnt, min=1.0)
        h_edge = torch.cat([node_feat[src_idx], node_feat[dst_idx]], dim=1)
        return torch.relu(self.lin(h_edge))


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


def make_synthetic(seed=42):
    rng = np.random.default_rng(seed)
    num_nodes, n_edges, feat_dim = 120, 2400, 16
    src = rng.integers(0, num_nodes, size=n_edges)
    dst = rng.integers(0, num_nodes, size=n_edges)
    y = np.zeros(n_edges, dtype=np.int64)
    atk_idx = rng.choice(n_edges, size=480, replace=False)
    y[atk_idx] = 1
    X = rng.normal(0.0, 1.0, size=(n_edges, feat_dim)).astype(np.float32)
    X[atk_idx] += rng.normal(2.2, 0.8, size=(len(atk_idx), feat_dim)).astype(np.float32)
    return src, dst, X, y, num_nodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="synthetic")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-2)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    src, dst, X, y, num_nodes = make_synthetic()
    split = int(0.7 * len(y))
    benign_mask = y[:split] == 0

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[:split][benign_mask])
    X_te = scaler.transform(X[split:])

    src_tr = torch.tensor(src[:split][benign_mask], dtype=torch.long, device=device)
    dst_tr = torch.tensor(dst[:split][benign_mask], dtype=torch.long, device=device)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)

    src_te = torch.tensor(src[split:], dtype=torch.long, device=device)
    dst_te = torch.tensor(dst[split:], dtype=torch.long, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)
    y_te = y[split:]

    # Self-supervised DGI-style training on benign edges (positive vs feature-permuted negative)
    encoder = AnomalEEncoder(in_edge_dim=X.shape[1]).to(device)
    disc = nn.Linear(64 * 2, 1).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(disc.parameters()), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    encoder.train()
    for _ in range(args.epochs):
        opt.zero_grad()
        h_pos = encoder(X_tr_t, src_tr, dst_tr, num_nodes)
        summary = h_pos.mean(dim=0, keepdim=True).expand_as(h_pos)
        perm = torch.randperm(X_tr_t.size(0), device=device)
        h_neg = encoder(X_tr_t[perm], src_tr, dst_tr, num_nodes)

        logits_pos = disc(torch.cat([h_pos, summary], dim=1)).squeeze(-1)
        logits_neg = disc(torch.cat([h_neg, summary], dim=1)).squeeze(-1)
        loss = bce(logits_pos, torch.ones_like(logits_pos)) + bce(logits_neg, torch.zeros_like(logits_neg))
        loss.backward()
        opt.step()

    encoder.eval()
    with torch.no_grad():
        emb_tr = encoder(X_tr_t, src_tr, dst_tr, num_nodes).cpu().numpy()
        emb_te = encoder(X_te_t, src_te, dst_te, num_nodes).cpu().numpy()

    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
    iso.fit(emb_tr)
    scores = -iso.decision_function(emb_te)

    metrics = evaluate_scores(y_te, scores)
    results = {
        "model": "Anomal-E",
        "dataset": args.dataset_name,
        "n_train_benign": int(len(emb_tr)),
        "n_test": int(len(y_te)),
        "seconds": round(time.time() - t0, 2),
        **metrics,
    }

    out_file = f"results/anomal_e/{args.dataset_name}_anomal_e.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_file}")


if __name__ == "__main__":
    main()

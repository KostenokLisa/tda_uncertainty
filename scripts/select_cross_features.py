"""Add all paired-attention (RTD) features and select a subset by cross-validation.

Steps
  1. CV (K-fold on the train set, several seeds) for: base features, base + all RTD features.
  2. Greedy forward selection of RTD features on top of the base features, scored by the
     mean CV metric. A feature is kept only if it improves the CV score by > --min_delta.
  3. Dev evaluation (multi-seed, trained on the full train set) of:
       base | base + all RTD | base + selected RTD | base + selected RTD, shuffled (null control)
     The shuffled control permutes the selected RTD columns across samples: a real gain must
     beat it, since adding columns also changes the network size and initialisation.

RTD features are standardised with statistics of the training part only (each fold, or the
full train set for the dev evaluation). Base features are left as in the e2e scripts, unless
--standardize all is given.

Selection never looks at the dev set; dev numbers are for reporting only.

Outputs (in --out_dir, default checkpoints/):
  cross_selection_log.csv        every CV evaluation (features, fold scores, mean)
  selected_cross_features.json   selected RTD features (names and column indices)
  cross_selection_dev.csv        per-seed dev scores of the four configurations

Usage:
  python scripts/select_cross_features.py
  python scripts/select_cross_features.py --cv_seeds 120 121 --max_steps 5 --folds 3
"""
import os
import csv
import json
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn.model_selection import KFold

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_utils import load_cross

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EN_COLA_DATA = os.path.join(ROOT, "en_cola")
INDICES_PATH = os.path.join(ROOT, "checkpoints", "best_feature_indices.json")
CROSS_DIR = os.path.join(ROOT, "crossbarcodes")
OUT_DIR = os.path.join(ROOT, "checkpoints")


# --------------------------------------------------------------------------- data
def load_base_tensors(data_dir, split):
    ripser = np.swapaxes(np.load(os.path.join(data_dir, f"{split}_ripser.npy")), 2, 3)
    graph = np.mean(np.load(os.path.join(data_dir, f"{split}_s_w_e_v_c_b0b1_m_k_lists_array_6.npy")), axis=4)
    template = np.load(os.path.join(data_dir, f"{split}_template.npy"))
    return {"ripser": ripser, "graph": graph, "template": template}


def base_features(tensors, indices):
    cols = []
    for name, tensor in tensors.items():
        for layer, head, feat in indices.get(name, []):
            cols.append(tensor[layer, head, feat].reshape(-1))
    return np.stack(cols, axis=1)


# --------------------------------------------------------------------------- model
def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ConfidenceLoss(nn.Module):
    def __init__(self, scaling_factor=0.01):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, p_batch, y_batch, c_batch):
        p_biased = c_batch * p_batch + (1 - c_batch) * y_batch
        L_t = -torch.sum(torch.log(p_biased + 1e-8) * y_batch)
        L_c = -torch.sum(torch.log(c_batch + 1e-8))
        return L_t + self.scaling_factor * L_c


class ScorePredictor(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.lin1 = nn.Linear(feature_dim, feature_dim * 4)
        self.act1 = nn.Sigmoid()
        self.lin2 = nn.Linear(feature_dim * 4, 1)
        self.act2 = nn.Sigmoid()

    def forward(self, x):
        return self.act2(self.lin2(self.act1(self.lin1(x))))


def train_and_score(X_tr, p_tr, y_tr, X_te, cfg, seed, device):
    """Same training procedure as scripts/e2e_*_attn.py; returns confidence scores for X_te."""
    set_seed(seed)
    model = ScorePredictor(X_tr.shape[1]).to(device)
    opt = Adam(model.parameters(), lr=cfg.lr)
    loss_fn = ConfidenceLoss(cfg.scaling)
    X = torch.tensor(X_tr, dtype=torch.float32, device=device)
    P = torch.tensor(p_tr, dtype=torch.float32, device=device)
    Y = torch.tensor(y_tr, dtype=torch.float32, device=device)
    bs = cfg.batch_size
    model.train()
    for _ in range(cfg.epochs):
        for i in range(0, len(X), bs):
            opt.zero_grad()
            loss = loss_fn(P[i:i + bs], Y[i:i + bs], model(X[i:i + bs]))
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X_te, dtype=torch.float32, device=device)).flatten().cpu().numpy()


def rejection_metric(scores, true_labels, pred_labels, step):
    """Area under the accuracy-rejection curve minus accuracy at 0% rejection (as in the e2e scripts)."""
    n = len(scores)
    correct = (true_labels == pred_labels).astype(np.float64)
    order = np.argsort(scores)[::-1]
    r_acc = [correct.mean()]
    for i in range(step, n, step):
        keep = order[:n - i]
        r_acc.append(correct[keep].mean())
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(r_acc, dx=step / n) - r_acc[0])


def standardize(train, *others):
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd[sd == 0] = 1.0
    return [(a - mu) / sd for a in (train, *others)]


def build(base_tr, cross_tr, cols, base_te=None, cross_te=None, std_all=False):
    """Stack base + selected cross columns; standardise using the training part only."""
    c_tr = cross_tr[:, cols] if cols else np.zeros((len(base_tr), 0))
    c_te = (cross_te[:, cols] if cols else np.zeros((len(base_te), 0))) if base_te is not None else None
    b_tr, b_te = base_tr, base_te
    if std_all:
        b_tr, b_te = standardize(base_tr, base_te) if base_te is not None else (standardize(base_tr)[0], None)
    if cols:
        if c_te is not None:
            c_tr, c_te = standardize(c_tr, c_te)
        else:
            c_tr = standardize(c_tr)[0]
    X_tr = np.hstack([b_tr, c_tr])
    X_te = np.hstack([b_te, c_te]) if base_te is not None else None
    return X_tr, X_te


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=EN_COLA_DATA)
    p.add_argument("--indices", default=INDICES_PATH)
    p.add_argument("--train_npz", default=os.path.join(CROSS_DIR, "cross_barcodes_stats_train.npz"))
    p.add_argument("--val_npz", default=os.path.join(CROSS_DIR, "cross_barcodes_stats_dev.npz"))
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--cv_seeds", type=int, nargs="+", default=[120, 121])
    p.add_argument("--dev_seeds", type=int, nargs="+", default=[120, 121, 122, 123, 124])
    p.add_argument("--max_steps", type=int, default=5, help="Max RTD features added by greedy selection")
    p.add_argument("--min_delta", type=float, default=0.0005, help="Min CV gain to accept a feature")
    p.add_argument("--standardize", choices=["cross", "all"], default="cross",
                   help="Standardise only RTD features (keeps baseline comparable) or all features")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--scaling", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--val_batch_size", type=int, default=4, help="Rejection-curve step, as in the e2e scripts")
    cfg = p.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    std_all = cfg.standardize == "all"
    os.makedirs(cfg.out_dir, exist_ok=True)

    # --- data
    names = ["sentence_source", "label", "label_notes", "sentence"]
    train_labels = pd.read_csv(os.path.join(cfg.data_dir, "texts", "in_domain_train.tsv"), sep="\t", names=names)["label"].values
    val_labels = pd.read_csv(os.path.join(cfg.data_dir, "texts", "in_domain_dev.tsv"), sep="\t", names=names)["label"].values
    sm = pd.read_csv(os.path.join(cfg.data_dir, "softmax_output.csv"))
    softmax_train = np.stack([sm["label_0"].values, sm["label_1"].values], axis=1)
    train_pred = softmax_train.argmax(axis=1)
    val_pred = pd.read_csv(os.path.join(cfg.data_dir, "val_predictions.csv"))["predicted_labels"].values
    target_train = np.eye(2)[train_labels]

    with open(cfg.indices) as f:
        indices = json.load(f)
    base_tr = base_features(load_base_tensors(cfg.data_dir, "train"), indices)
    base_dv = base_features(load_base_tensors(cfg.data_dir, "dev"), indices)
    cross_tr, cross_names = load_cross(cfg.train_npz)
    cross_dv, cross_names_dv = load_cross(cfg.val_npz)
    assert cross_names == cross_names_dv, "train and dev RTD files cover different head pairs"
    assert len(base_tr) == len(cross_tr) == len(train_labels), "train sample counts differ"
    assert len(base_dv) == len(cross_dv) == len(val_labels), "dev sample counts differ"
    n_cross = cross_tr.shape[1]
    print(f"Base features: {base_tr.shape[1]} | RTD features: {n_cross} | train N={len(base_tr)} | dev N={len(base_dv)}")
    print(f"Train BERT error rate: {np.mean(train_pred != train_labels):.4f} | dev: {np.mean(val_pred != val_labels):.4f}")

    # --- CV on train
    folds = list(KFold(n_splits=cfg.folds, shuffle=True, random_state=42).split(base_tr))
    log_path = os.path.join(cfg.out_dir, "cross_selection_log.csv")
    log_f = open(log_path, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["stage", "features", "n_cross", "cv_mean", "cv_std", "scores"])

    def cv(cols, stage):
        t0 = time.time()
        scores = []
        for seed in cfg.cv_seeds:
            for tr_idx, va_idx in folds:
                X_tr, X_va = build(base_tr[tr_idx], cross_tr[tr_idx], cols, base_tr[va_idx], cross_tr[va_idx], std_all)
                s = train_and_score(X_tr, softmax_train[tr_idx], target_train[tr_idx], X_va, cfg, seed, device)
                scores.append(rejection_metric(s, train_labels[va_idx], train_pred[va_idx], cfg.val_batch_size))
        mean, std = float(np.mean(scores)), float(np.std(scores))
        feats = "+".join(cross_names[c] for c in cols) or "base"
        log.writerow([stage, feats, len(cols), mean, std, " ".join(f"{x:.5f}" for x in scores)])
        log_f.flush()
        print(f"  [{stage}] {feats[:90]:<90} CV {mean:.4f} ± {std:.4f} ({time.time() - t0:.0f}s)")
        return mean

    print(f"\n=== CV on train: {cfg.folds} folds x {len(cfg.cv_seeds)} seeds ===")
    cv_base = cv([], "base")
    cv_all = cv(list(range(n_cross)), "all")

    print("\n=== Greedy forward selection ===")
    selected, best = [], cv_base
    for step in range(cfg.max_steps):
        remaining = [c for c in range(n_cross) if c not in selected]
        if not remaining:
            break
        trial = {c: cv(selected + [c], f"step{step + 1}") for c in remaining}
        c_best = max(trial, key=trial.get)
        if trial[c_best] - best <= cfg.min_delta:
            print(f"Step {step + 1}: best {cross_names[c_best]} CV {trial[c_best]:.4f} "
                  f"does not beat {best:.4f} by > {cfg.min_delta}; stopping.")
            break
        selected.append(c_best)
        best = trial[c_best]
        print(f"Step {step + 1}: added {cross_names[c_best]} -> CV {best:.4f}")
    log_f.close()

    with open(os.path.join(cfg.out_dir, "selected_cross_features.json"), "w") as f:
        json.dump({
            "selected": [{"name": cross_names[c], "column": c} for c in selected],
            "cv_base": cv_base, "cv_all": cv_all, "cv_selected": best,
            "folds": cfg.folds, "cv_seeds": cfg.cv_seeds, "standardize": cfg.standardize,
        }, f, indent=2)

    # --- Dev evaluation (reporting only)
    print(f"\n=== Dev evaluation: {len(cfg.dev_seeds)} seeds, trained on full train ===")
    rng = np.random.default_rng(0)
    configs = {"base": [], "all_rtd": list(range(n_cross))}
    if selected:
        configs["selected_rtd"] = selected
        configs["selected_rtd_shuffled"] = selected
    dev_rows, summary = [], {}
    for name, cols in configs.items():
        c_tr, c_dv = cross_tr, cross_dv
        if name.endswith("_shuffled"):
            c_tr, c_dv = cross_tr.copy(), cross_dv.copy()
            for c in cols:
                c_tr[:, c] = rng.permutation(c_tr[:, c])
                c_dv[:, c] = rng.permutation(c_dv[:, c])
        X_tr, X_dv = build(base_tr, c_tr, cols, base_dv, c_dv, std_all)
        scores = []
        for seed in cfg.dev_seeds:
            s = train_and_score(X_tr, softmax_train, target_train, X_dv, cfg, seed, device)
            m = rejection_metric(s, val_labels, val_pred, cfg.val_batch_size)
            scores.append(m)
            dev_rows.append({"config": name, "seed": seed, "dev_metric": m})
        summary[name] = (np.mean(scores), np.std(scores))
        print(f"  {name:<22} dev {summary[name][0]:.4f} ± {summary[name][1]:.4f}")

    with open(os.path.join(cfg.out_dir, "cross_selection_dev.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed", "dev_metric"])
        w.writeheader()
        w.writerows(dev_rows)

    print("\n=== Summary ===")
    print(f"CV   base {cv_base:.4f} | all RTD {cv_all:.4f} | selected {best:.4f}")
    print("Selected RTD features:", [cross_names[c] for c in selected] or "none")
    print("Dev  " + " | ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in summary.items()))
    print(f"Logs in {cfg.out_dir}")


if __name__ == "__main__":
    main()

"""Paired-attention score predictor: single-attention features + selected cross (RTD) features.

Trains the score predictor on the base single-attention features plus a fixed set of RTD
head-pair features (default: the top pairs of the layer-11 odd x even sweep), over several
seeds and with longer training. The dev metric is logged every --eval_every epochs.

Configurations (each over all --seeds):
    base              single-attention features only
    paired            base + selected RTD pairs
    paired_shuffled   base + selected RTD pairs permuted across samples (null control:
                      same input size, no information; a real gain must beat it)

Selected RTD columns are standardised with train statistics (--standardize).

Note: the default pairs were picked on the dev set by the single-feature sweep, so dev
numbers for "paired" are optimistic; confirm on held-out data.

Outputs (checkpoints/):
    paired_attn_results.csv   config, seed, epoch, dev metric
    paired_attn_summary.json  mean ± std per config and epoch

Usage:
    python scripts/e2e_paired_attn.py
    python scripts/e2e_paired_attn.py --epochs 300 --eval_every 50 --pairs l11-h1_x_l11-h4 l11-h5_x_l11-h4
"""
import os
import sys
import json
import random
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_utils import load_cross

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
EN_COLA_DATA = os.path.join(ROOT, "en_cola")
INDICES_PATH = os.path.join(ROOT, "checkpoints", "best_feature_indices.json")
TRAIN_NPZ_PATH = os.path.join(ROOT, "crossbarcodes", "cross_barcodes_stats_train.npz")
VAL_NPZ_PATH = os.path.join(ROOT, "crossbarcodes", "cross_barcodes_stats_dev.npz")
OUT_DIR = os.path.join(ROOT, "checkpoints")

# Top pairs of the layer-11 odd x even single-feature sweep (seed 120, delta > +0.0015)
DEFAULT_PAIRS = [
    "l11-h1_x_l11-h4",
    "l11-h5_x_l11-h4",
    "l11-h7_x_l11-h4",
    "l11-h9_x_l11-h4",
    "l11-h5_x_l11-h10",
]


def set_seed(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --- Data ---
def load_base_tensors(data_dir, split):
    ripser = np.swapaxes(np.load(os.path.join(data_dir, f"{split}_ripser.npy")), 2, 3)
    graph = np.mean(np.load(os.path.join(data_dir, f"{split}_s_w_e_v_c_b0b1_m_k_lists_array_6.npy")), axis=4)
    template = np.load(os.path.join(data_dir, f"{split}_template.npy"))
    return {'ripser': ripser, 'graph': graph, 'template': template}


def load_feature_dataset(tensor_dict, indices_file):
    if not os.path.exists(indices_file):
        raise FileNotFoundError(f"Indices file not found at {indices_file}.")
    with open(indices_file, "r") as f:
        precomputed_indices = json.load(f)
    cols = []
    for name, tensor in tensor_dict.items():
        for layer_idx, head_idx, feat_idx in precomputed_indices.get(name, []):
            cols.append(tensor[layer_idx, head_idx, feat_idx].reshape(-1))
    return np.stack(cols, axis=1)


def standardize(train, other):
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd == 0] = 1.0
    return (train - mu) / sd, (other - mu) / sd


# --- Model ---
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
        super(ScorePredictor, self).__init__()
        self.lin1 = nn.Linear(feature_dim, feature_dim * 4)
        self.act1 = nn.Sigmoid()
        self.lin2 = nn.Linear(feature_dim * 4, 1)
        self.act2 = nn.Sigmoid()

    def forward(self, x):
        x = self.act1(self.lin1(x))
        x = self.act2(self.lin2(x))
        return x


def rejection_metric(scores, true_labels, pred_labels, step):
    """Area under the accuracy-rejection curve minus accuracy at 0% rejection."""
    n = len(scores)
    correct = (true_labels == pred_labels).astype(np.float64)
    order = np.argsort(scores)[::-1]
    r_acc = [correct.mean()]
    for i in range(step, n, step):
        r_acc.append(correct[order[:n - i]].mean())
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(r_acc, dx=step / n) - r_acc[0])


def train_and_eval(X_tr, softmax_tr, target_tr, X_val, val_labels, val_pred, args, seed, device):
    """Same training as e2e_single_attn.py; returns {epoch: dev metric} at every eval point."""
    set_seed(seed)
    model = ScorePredictor(X_tr.shape[1]).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    loss_fn = ConfidenceLoss(scaling_factor=args.scaling)
    X = torch.tensor(X_tr, dtype=torch.float32, device=device)
    P = torch.tensor(softmax_tr, dtype=torch.float32, device=device)
    Y = torch.tensor(target_tr, dtype=torch.float32, device=device)
    Xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    bs = args.batch_size

    results = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i in range(0, len(X), bs):
            optimizer.zero_grad()
            loss = loss_fn(P[i:i + bs], Y[i:i + bs], model(X[i:i + bs]))
            loss.backward()
            optimizer.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                scores = model(Xv).flatten().cpu().numpy()
            results[epoch] = rejection_metric(scores, val_labels, val_pred, args.val_batch_size)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", type=str, default=EN_COLA_DATA)
    parser.add_argument("--indices", type=str, default=INDICES_PATH, help="Path to precomputed feature indices JSON")
    parser.add_argument("--train_npz", type=str, default=TRAIN_NPZ_PATH, help="Train cross_barcodes_stats npz file")
    parser.add_argument("--val_npz", type=str, default=VAL_NPZ_PATH, help="Val cross_barcodes_stats npz file")
    parser.add_argument("--pairs", type=str, nargs="+", default=DEFAULT_PAIRS, help="RTD head pairs to add")
    parser.add_argument("--seeds", type=int, nargs="+", default=[120, 121, 122, 123, 124])
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--eval_every", type=int, default=25, help="Evaluate on dev every N epochs")
    parser.add_argument("--scaling", type=float, default=0.01, help="Confidence loss scaling factor")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--val_batch_size", type=int, default=4, help="Rejection-curve step")
    parser.add_argument("--standardize", choices=["cross", "all", "none"], default="cross",
                        help="Standardise the RTD columns only (default), all features, or nothing")
    parser.add_argument("--no_control", action="store_true", help="Skip the shuffled-pairs control")
    parser.add_argument("--out_dir", type=str, default=OUT_DIR)
    args = parser.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # --- 1. Labels, BERT outputs, base features
    names = ['sentence_source', 'label', 'label_notes', 'sentence']
    train_labels = pd.read_csv(os.path.join(args.data_dir, "texts", "in_domain_train.tsv"), sep='\t', names=names)["label"].values
    val_labels = pd.read_csv(os.path.join(args.data_dir, "texts", "in_domain_dev.tsv"), sep='\t', names=names)["label"].values
    target_train = np.eye(2)[train_labels]
    sm = pd.read_csv(os.path.join(args.data_dir, "softmax_output.csv"), sep=",")
    softmax_train = np.stack((sm["label_0"].values, sm["label_1"].values), axis=1)
    val_pred = pd.read_csv(os.path.join(args.data_dir, "val_predictions.csv"), sep=",")["predicted_labels"].values

    base_tr = load_feature_dataset(load_base_tensors(args.data_dir, "train"), args.indices)
    base_val = load_feature_dataset(load_base_tensors(args.data_dir, "dev"), args.indices)

    # --- 2. Selected RTD pairs
    cross_tr, pair_names = load_cross(args.train_npz)
    cross_val, val_pair_names = load_cross(args.val_npz)
    if pair_names != val_pair_names:
        raise ValueError("Train and val cross-barcode files cover different head pairs; regenerate both.")
    missing = [p for p in args.pairs if p not in pair_names]
    if missing:
        raise ValueError(f"Pairs not in {args.train_npz}: {missing}\nAvailable: {pair_names}")
    cols = [pair_names.index(p) for p in args.pairs]
    sel_tr, sel_val = cross_tr[:, cols], cross_val[:, cols]

    rng = np.random.default_rng(0)
    shuf_tr = np.stack([rng.permutation(sel_tr[:, c]) for c in range(sel_tr.shape[1])], axis=1)
    shuf_val = np.stack([rng.permutation(sel_val[:, c]) for c in range(sel_val.shape[1])], axis=1)

    def assemble(extra_tr, extra_val):
        b_tr, b_val = base_tr, base_val
        if args.standardize == "all":
            b_tr, b_val = standardize(base_tr, base_val)
        if extra_tr is None:
            return b_tr, b_val
        if args.standardize != "none":
            extra_tr, extra_val = standardize(extra_tr, extra_val)
        return np.hstack([b_tr, extra_tr]), np.hstack([b_val, extra_val])

    configs = {"base": assemble(None, None), "paired": assemble(sel_tr, sel_val)}
    if not args.no_control:
        configs["paired_shuffled"] = assemble(shuf_tr, shuf_val)

    print(f"Base features: {base_tr.shape[1]} | RTD pairs: {args.pairs}")
    print(f"Seeds: {args.seeds} | epochs: {args.epochs} (eval every {args.eval_every}) | standardize: {args.standardize}")

    # --- 3. Train / evaluate
    rows = []
    for name, (X_tr, X_val) in configs.items():
        for seed in args.seeds:
            res = train_and_eval(X_tr, softmax_train, target_train, X_val, val_labels, val_pred, args, seed, device)
            for epoch, m in res.items():
                rows.append({"config": name, "seed": seed, "epoch": epoch, "dev_metric": m})
            print(f"{name:<16} seed {seed} | " + " ".join(f"e{e}:{m:.4f}" for e, m in res.items()))

    # --- 4. Summary
    df = pd.DataFrame(rows)
    summary = df.groupby(["config", "epoch"])["dev_metric"].agg(["mean", "std"]).reset_index()
    table = summary.pivot(index="epoch", columns="config", values="mean")
    std_table = summary.pivot(index="epoch", columns="config", values="std")
    print("\n=== Dev metric, mean ± std over seeds ===")
    for epoch in table.index:
        print(f"epoch {epoch:>4} | " + " | ".join(
            f"{c} {table.loc[epoch, c]:.4f}±{std_table.loc[epoch, c]:.4f}" for c in table.columns))
    if "paired_shuffled" in table.columns:
        gain = table["paired"] - table["paired_shuffled"]
        print("\nPaired gain over shuffled control: " + " ".join(f"e{e}:{g:+.4f}" for e, g in gain.items()))
    print("Picking the best epoch on dev is optimistic; compare configs at the same epoch.")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "paired_attn_results.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(args.out_dir, "paired_attn_summary.json"), "w") as f:
        json.dump({
            "pairs": args.pairs, "seeds": args.seeds, "epochs": args.epochs, "standardize": args.standardize,
            "summary": {c: {int(e): {"mean": float(table.loc[e, c]), "std": float(std_table.loc[e, c])}
                            for e in table.index} for c in table.columns},
        }, f, indent=2)
    print(f"Saved {csv_path} and paired_attn_summary.json")

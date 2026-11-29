"""Report the scale of the attention features fed to the score predictor.

For every selected single-attention feature (from the indices JSON) and every
paired-attention (cross-barcode RTD) feature it prints, per split:
    mean, std, min, p1, median, p99, max, fraction of zeros
plus two diagnostics:
    std_ratio   feature std / median std of the selected base features (scale mismatch)
    shift       (dev mean - train mean) / train std (train/dev distribution shift)

Usage:
    python scripts/feature_scale.py
    python scripts/feature_scale.py --out checkpoints/feature_scale_report.csv
"""
import os
import json
import argparse

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EN_COLA_DATA = os.path.join(ROOT, "en_cola")
INDICES_PATH = os.path.join(ROOT, "checkpoints", "best_feature_indices.json")
CROSS_DIR = os.path.join(ROOT, "crossbarcodes")
OUTPUT_CSV_PATH = os.path.join(ROOT, "checkpoints", "feature_scale_report.csv")


def load_base_tensors(data_dir, split):
    """Feature tensors laid out as (layers, heads, features, N), as in the e2e scripts."""
    ripser = np.swapaxes(np.load(os.path.join(data_dir, f"{split}_ripser.npy")), 2, 3)
    graph = np.mean(np.load(os.path.join(data_dir, f"{split}_s_w_e_v_c_b0b1_m_k_lists_array_6.npy")), axis=4)
    template = np.load(os.path.join(data_dir, f"{split}_template.npy"))
    return {"ripser": ripser, "graph": graph, "template": template}


def base_features(tensors, indices):
    cols = {}
    for name, tensor in tensors.items():
        for layer, head, feat in indices.get(name, []):
            cols[f"{name}:l{layer}-h{head}-f{feat}"] = tensor[layer, head, feat].reshape(-1)
    return cols


def cross_features(npz_path):
    data = np.load(npz_path)
    stats = data["stats"]
    head_layers = [int(x) for x in data["head_layers"]] if "head_layers" in data.files else [1, 3, 5, 7, 9]
    layer_heads = [int(x) for x in data["layer_heads"]] if "layer_heads" in data.files else [0, 2, 4, 6, 8, 10]
    fixed_layer = int(data["fixed_layer"]) if "fixed_layer" in data.files else 11
    fixed_head = int(data["fixed_head"]) if "fixed_head" in data.files else 11
    expected = (len(head_layers), len(layer_heads))
    if stats.shape[1:] != expected:
        if "head_layers" not in data.files and stats.shape[1:] == expected[::-1]:
            # Legacy file (no metadata) stored as (N, layer_heads, head_layers): transpose
            print(f"[warn] {os.path.basename(npz_path)}: legacy layout {stats.shape}, transposing to (N, {expected[0]}, {expected[1]})")
            stats = stats.swapaxes(1, 2)
        else:
            raise ValueError(f"{npz_path}: stats shape {stats.shape} does not match expected (N, {expected[0]}, {expected[1]})")
    cols = {}
    for k, layer in enumerate(head_layers):
        for j, head in enumerate(layer_heads):
            cols[f"rtd:l{fixed_layer}-h{head}_x_l{layer}-h{fixed_head}"] = stats[:, k, j]
    return cols


def describe(values):
    v = np.asarray(values, dtype=np.float64)
    return {
        "mean": v.mean(), "std": v.std(), "min": v.min(),
        "p1": np.percentile(v, 1), "median": np.median(v), "p99": np.percentile(v, 99),
        "max": v.max(), "frac_zero": float(np.mean(v == 0)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=EN_COLA_DATA, help="Directory with single-attention feature .npy files")
    p.add_argument("--indices", default=INDICES_PATH, help="Selected feature indices JSON")
    p.add_argument("--cross_dir", default=CROSS_DIR, help="Directory with cross_barcodes_stats_{split}.npz")
    p.add_argument("--splits", nargs="+", default=["train", "dev"])
    p.add_argument("--out", default=OUTPUT_CSV_PATH, help="Output CSV path")
    args = p.parse_args()

    with open(args.indices) as f:
        indices = json.load(f)

    rows = []
    for split in args.splits:
        feats = {("base", n): v for n, v in base_features(load_base_tensors(args.data_dir, split), indices).items()}
        npz = os.path.join(args.cross_dir, f"cross_barcodes_stats_{split}.npz")
        if os.path.exists(npz):
            feats.update({("cross", n): v for n, v in cross_features(npz).items()})
        else:
            print(f"[warn] {npz} not found, skipping cross features for {split}")
        for (group, name), v in feats.items():
            rows.append({"split": split, "group": group, "feature": name, **describe(v)})

    df = pd.DataFrame(rows)

    # Scale mismatch relative to the base features of the same split
    base_std = df[df.group == "base"].groupby("split")["std"].median()
    df["std_ratio"] = df["std"] / df["split"].map(base_std)

    # Train -> dev shift in units of train std
    if {"train", "dev"} <= set(args.splits):
        tr = df[df.split == "train"].set_index("feature")
        dv = df[df.split == "dev"].set_index("feature")
        shift = (dv["mean"] - tr["mean"]) / tr["std"].replace(0, np.nan)
        df["shift"] = df["feature"].map(shift)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)

    pd.set_option("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.4g}".format)
    print(df.to_string(index=False))
    print("\n=== Summary per group (median over features) ===")
    print(df.groupby(["split", "group"])[["mean", "std", "min", "max", "std_ratio"]].median())
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

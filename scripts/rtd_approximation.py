"""Compute approximate cross-barcode (RTD) statistics between attention matrices.

Inputs (produced by scripts/get_crossbarcodes.sh -> grab_weights.py):
    <data_dir>/{split}_attn_layers_11_heads_0_2_4_6_8_10.npy   (layer fixed, heads vary)
    <data_dir>/{split}_attn_layers_1_3_5_7_9_heads_11.npy      (head fixed, layers vary)
Output:
    <data_dir>/cross_barcodes_stats_{split}.npz  (key: stats, shape (N, N_layers, N_heads))

Usage: python scripts/rtd_approximation.py --split train|dev
"""
import os
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(ROOT, "en_cola", "crossbarcodes")


def prim_algo_simplified(adjacency_matrix):
    n = adjacency_matrix.shape[0]
    infty = torch.max(adjacency_matrix).item() + 10
    dst = torch.ones(n, device=adjacency_matrix.device) * infty
    ancestors = -torch.ones(n, dtype=torch.long, device=adjacency_matrix.device)
    visited = torch.zeros(n, dtype=torch.bool, device=adjacency_matrix.device)

    v = 0
    s = 0.0
    for _ in range(n - 1):
        visited[v] = True
        ancestors[dst > adjacency_matrix[v]] = v
        dst = torch.minimum(dst, adjacency_matrix[v])
        dst[visited] = infty
        v = torch.argmin(dst).item()
        s += adjacency_matrix[v, ancestors[v]]
    return s


class RTD_simplified_summ_only(nn.Module):
    def forward(self, a1, a2):
        q1 = torch.quantile(a1, 0.9)
        q2 = torch.quantile(a2, 0.9)
        r1 = a1 / (q1 + 1e-8)
        r2 = a2 / (q2 + 1e-8)
        rmin = torch.minimum(r1, r2)

        rmin_sum = prim_algo_simplified(rmin)
        r1_sum = prim_algo_simplified(r1)
        r2_sum = prim_algo_simplified(r2)
        return r1_sum - rmin_sum + r2_sum - rmin_sum


def process_single_sample(args):
    i, layer_sample, head_sample = args
    rtd_approx = RTD_simplified_summ_only()
    # layer_sample: (1, N_heads, L, L); head_sample: (N_layers, 1, L, L)
    n_layers = head_sample.shape[0]
    n_heads = layer_sample.shape[1]
    stats = np.zeros((n_layers, n_heads))
    with torch.no_grad():
        for k in range(n_layers):
            a2 = torch.tensor(head_sample[k, 0], dtype=torch.float32)
            for j in range(n_heads):
                a1 = torch.tensor(layer_sample[0, j], dtype=torch.float32)
                stats[k, j] = rtd_approx(a1, a2).item()
    return i, stats


def compute_rtd_parallel(attn_layer, attn_head, max_workers=None):
    n = attn_layer.shape[0]
    n_layers = attn_head.shape[1]
    n_heads = attn_layer.shape[2]
    out = np.zeros((n, n_layers, n_heads))
    max_workers = max_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"Using {max_workers} workers for {n} samples; result shape ({n}, {n_layers}, {n_heads})")

    tasks = [(i, attn_layer[i], attn_head[i]) for i in range(n)]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(process_single_sample, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=n, desc="Parallel RTD calculation"):
            i, stats = f.result()
            out[i] = stats
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "dev"], required=True, help="Dataset split to process")
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Directory with attention .npy files and output")
    p.add_argument("--workers", type=int, default=None, help="Number of CPU workers")
    args = p.parse_args()

    # layer idx fixed (11), head idx varies / head idx fixed (11), layer idx varies
    layer_path = os.path.join(args.data_dir, f"{args.split}_attn_layers_11_heads_0_2_4_6_8_10.npy")
    head_path = os.path.join(args.data_dir, f"{args.split}_attn_layers_1_3_5_7_9_heads_11.npy")
    attn_layer = np.load(layer_path)
    attn_head = np.load(head_path)

    stats = compute_rtd_parallel(attn_layer, attn_head, args.workers)

    out_path = os.path.join(args.data_dir, f"cross_barcodes_stats_{args.split}.npz")
    np.savez_compressed(out_path, stats=stats)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

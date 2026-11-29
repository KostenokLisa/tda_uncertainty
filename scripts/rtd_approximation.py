"""Compute approximate cross-barcode (RTD) statistics between attention matrices.

Inputs (produced by scripts/get_crossbarcodes.sh -> grab_weights.py):
    <data_dir>/{split}_attn_layers_{fixed_layer}_heads_{layer_heads}.npy  (layer fixed, heads vary)
    <data_dir>/{split}_attn_layers_{head_layers}_heads_{fixed_head}.npy   (head fixed, layers vary)
Output:
    <data_dir>/cross_barcodes_stats_{split}.npz
        stats       (N, len(head_layers), len(layer_heads));
                    stats[i, k, j] = RTD(l{fixed_layer}-h{layer_heads[j]}, l{head_layers[k]}-h{fixed_head})
        head_layers, layer_heads, fixed_layer, fixed_head  (index metadata)

Each attention matrix is cropped to the sentence's real tokens (padding removed) and
converted to a distance matrix d = 1 - max(A, A^T) before RTD.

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
DEFAULT_DATA_DIR = os.path.join(ROOT, "crossbarcodes")


def prim_algo_simplified(adjacency_matrix):
    """Total MST weight of a symmetric distance matrix (Prim's algorithm)."""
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
    """Approximate RTD between two distance matrices on the same vertex set."""

    def forward(self, d1, d2):
        q1 = torch.quantile(d1, 0.9)
        q2 = torch.quantile(d2, 0.9)
        r1 = d1 / (q1 + 1e-8)
        r2 = d2 / (q2 + 1e-8)
        rmin = torch.minimum(r1, r2)

        rmin_sum = prim_algo_simplified(rmin)
        r1_sum = prim_algo_simplified(r1)
        r2_sum = prim_algo_simplified(r2)
        return r1_sum - rmin_sum + r2_sum - rmin_sum


def sentence_length(attn):
    """Number of real tokens, inferred from attention (L, L).

    Padding keys are masked, so their columns are exactly zero for every query.
    Real tokens are a prefix ([CLS] ... [SEP]), so count the non-zero columns.
    """
    return max(int((attn.astype(np.float32).sum(axis=0) > 0).sum()), 1)


def to_distance(attn, n, crop=True, similarity=False):
    """Crop to n real tokens and turn attention into a symmetric distance matrix."""
    a = attn.astype(np.float32)
    if crop:
        a = a[:n, :n]
    if not similarity:
        a = 1.0 - np.maximum(a, a.T)
    return torch.from_numpy(np.ascontiguousarray(a))


def process_single_sample(args):
    i, layer_sample, head_sample, crop, similarity = args
    rtd_approx = RTD_simplified_summ_only()
    # layer_sample: (1, N_heads, L, L); head_sample: (N_layers, 1, L, L)
    n_layers = head_sample.shape[0]
    n_heads = layer_sample.shape[1]
    n = sentence_length(layer_sample[0, 0])
    stats = np.zeros((n_layers, n_heads))
    if n < 2:
        return i, stats
    with torch.no_grad():
        d1s = [to_distance(layer_sample[0, j], n, crop, similarity) for j in range(n_heads)]
        for k in range(n_layers):
            d2 = to_distance(head_sample[k, 0], n, crop, similarity)
            for j in range(n_heads):
                stats[k, j] = float(rtd_approx(d1s[j], d2))
    return i, stats


def compute_rtd_parallel(attn_layer, attn_head, max_workers=None, crop=True, similarity=False):
    n = attn_layer.shape[0]
    n_layers = attn_head.shape[1]
    n_heads = attn_layer.shape[2]
    out = np.zeros((n, n_layers, n_heads))
    max_workers = max_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"Using {max_workers} workers for {n} samples; result shape ({n}, {n_layers}, {n_heads})")

    tasks = [(i, attn_layer[i], attn_head[i], crop, similarity) for i in range(n)]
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
    p.add_argument("--fixed_layer", type=int, default=11, help="Layer of the 'layer fixed, heads vary' file")
    p.add_argument("--layer_heads", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10], help="Heads in that file")
    p.add_argument("--fixed_head", type=int, default=11, help="Head of the 'head fixed, layers vary' file")
    p.add_argument("--head_layers", type=int, nargs="+", default=[1, 3, 5, 7, 9], help="Layers in that file")
    p.add_argument("--no_crop", action="store_true", help="Legacy: keep padding tokens")
    p.add_argument("--similarity", action="store_true", help="Legacy: use raw attention instead of 1 - max(A, A^T)")
    args = p.parse_args()

    j = lambda xs: "_".join(map(str, xs))
    layer_path = os.path.join(args.data_dir, f"{args.split}_attn_layers_{args.fixed_layer}_heads_{j(args.layer_heads)}.npy")
    head_path = os.path.join(args.data_dir, f"{args.split}_attn_layers_{j(args.head_layers)}_heads_{args.fixed_head}.npy")
    attn_layer = np.load(layer_path, mmap_mode="r")
    attn_head = np.load(head_path, mmap_mode="r")
    assert attn_layer.shape[0] == attn_head.shape[0], "sample counts differ between attention files"
    assert attn_layer.shape[2] == len(args.layer_heads) and attn_head.shape[1] == len(args.head_layers), \
        f"attention shapes {attn_layer.shape}, {attn_head.shape} do not match --layer_heads/--head_layers"

    stats = compute_rtd_parallel(attn_layer, attn_head, args.workers,
                                 crop=not args.no_crop, similarity=args.similarity)

    out_path = os.path.join(args.data_dir, f"cross_barcodes_stats_{args.split}.npz")
    np.savez_compressed(
        out_path, stats=stats,
        head_layers=np.array(args.head_layers), layer_heads=np.array(args.layer_heads),
        fixed_layer=args.fixed_layer, fixed_head=args.fixed_head,
    )
    print(f"Saved {out_path} with stats shape {stats.shape}")


if __name__ == "__main__":
    main()

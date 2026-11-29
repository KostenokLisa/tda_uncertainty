"""Compute approximate cross-barcode (RTD) statistics between two sets of attention heads.

Every head in set A is paired with every head in set B. Each set is one attention file
produced by grab_weights.py (see scripts/get_crossbarcodes.sh):
    <data_dir>/{split}_attn_layers_{layers_a}_heads_{heads_a}.npy   (N, len(layers_a), len(heads_a), L, L)
    <data_dir>/{split}_attn_layers_{layers_b}_heads_{heads_b}.npy
Output:
    <data_dir>/cross_barcodes_stats_{split}.npz   (or --out_name)
        stats    (N, nA, nB); stats[i, a, b] = RTD(names_a[a], names_b[b])
        names_a, names_b   head labels such as "l11-h1"

Each attention matrix is cropped to the sentence's real tokens (padding removed) and
converted to a distance matrix d = 1 - max(A, A^T) before RTD.

Default: last layer, odd heads x even heads (l11 h1,3,5,7,9,11 x l11 h0,2,4,6,8,10).
Previous grid: --layers_a 11 --heads_a 0 2 4 6 8 10 --layers_b 1 3 5 7 9 --heads_b 11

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


def flat_heads(sample):
    """(n_layers, n_heads, L, L) -> list of (L, L) matrices, layers outer, heads inner."""
    return [sample[l, h] for l in range(sample.shape[0]) for h in range(sample.shape[1])]


def process_single_sample(args):
    i, sample_a, sample_b, crop, similarity = args
    rtd_approx = RTD_simplified_summ_only()
    mats_a, mats_b = flat_heads(sample_a), flat_heads(sample_b)
    stats = np.zeros((len(mats_a), len(mats_b)))
    n = sentence_length(mats_a[0])
    if n < 2:
        return i, stats
    with torch.no_grad():
        d_a = [to_distance(m, n, crop, similarity) for m in mats_a]
        d_b = [to_distance(m, n, crop, similarity) for m in mats_b]
        for a, da in enumerate(d_a):
            for b, db in enumerate(d_b):
                stats[a, b] = float(rtd_approx(da, db))
    return i, stats


def compute_rtd_parallel(attn_a, attn_b, max_workers=None, crop=True, similarity=False):
    n = attn_a.shape[0]
    n_a = attn_a.shape[1] * attn_a.shape[2]
    n_b = attn_b.shape[1] * attn_b.shape[2]
    out = np.zeros((n, n_a, n_b))
    max_workers = max_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"Using {max_workers} workers for {n} samples; result shape ({n}, {n_a}, {n_b})")

    tasks = [(i, attn_a[i], attn_b[i], crop, similarity) for i in range(n)]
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
    p.add_argument("--layers_a", type=int, nargs="+", default=[11], help="Layers of head set A")
    p.add_argument("--heads_a", type=int, nargs="+", default=[1, 3, 5, 7, 9, 11], help="Heads of head set A")
    p.add_argument("--layers_b", type=int, nargs="+", default=[11], help="Layers of head set B")
    p.add_argument("--heads_b", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10], help="Heads of head set B")
    p.add_argument("--out_name", default=None, help="Output file name (default cross_barcodes_stats_{split}.npz)")
    p.add_argument("--no_crop", action="store_true", help="Legacy: keep padding tokens")
    p.add_argument("--similarity", action="store_true", help="Legacy: use raw attention instead of 1 - max(A, A^T)")
    args = p.parse_args()

    j = lambda xs: "_".join(map(str, xs))
    path_a = os.path.join(args.data_dir, f"{args.split}_attn_layers_{j(args.layers_a)}_heads_{j(args.heads_a)}.npy")
    path_b = os.path.join(args.data_dir, f"{args.split}_attn_layers_{j(args.layers_b)}_heads_{j(args.heads_b)}.npy")
    attn_a = np.load(path_a, mmap_mode="r")
    attn_b = np.load(path_b, mmap_mode="r")
    for path, attn, layers, heads in ((path_a, attn_a, args.layers_a, args.heads_a), (path_b, attn_b, args.layers_b, args.heads_b)):
        if attn.shape[1:3] != (len(layers), len(heads)):
            raise ValueError(f"{path}: shape {attn.shape} does not match {len(layers)} layers x {len(heads)} heads")
    if attn_a.shape[0] != attn_b.shape[0]:
        raise ValueError("sample counts differ between attention files")

    names_a = [f"l{l}-h{h}" for l in args.layers_a for h in args.heads_a]
    names_b = [f"l{l}-h{h}" for l in args.layers_b for h in args.heads_b]
    print(f"A: {names_a}\nB: {names_b}")

    stats = compute_rtd_parallel(attn_a, attn_b, args.workers, crop=not args.no_crop, similarity=args.similarity)

    out_path = os.path.join(args.data_dir, args.out_name or f"cross_barcodes_stats_{args.split}.npz")
    np.savez_compressed(out_path, stats=stats, names_a=np.array(names_a), names_b=np.array(names_b))
    print(f"Saved {out_path} with stats shape {stats.shape}")


if __name__ == "__main__":
    main()

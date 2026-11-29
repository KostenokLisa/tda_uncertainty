"""Shared reader for cross-barcode (RTD) feature files written by rtd_approximation.py.

load_cross(path) -> (features (N, P), names [P])
    names look like "l11-h1_x_l11-h0" (head A x head B).

Supported file versions:
    v3  stats (N, nA, nB) + names_a, names_b         (current rtd_approximation.py)
    v2  stats (N, K, J)   + head_layers, layer_heads, fixed_layer, fixed_head
    v1  stats only, (N, 5, 6) or legacy transposed (N, 6, 5): layer 11 heads 0..10 even x layers 1..9 odd head 11
"""
import os
import numpy as np


def load_cross(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cross-barcode file not found: {path}")
    data = np.load(path)
    stats = data["stats"]
    n = stats.shape[0]

    if "names_a" in data.files:  # v3
        names_a = [str(x) for x in data["names_a"]]
        names_b = [str(x) for x in data["names_b"]]
        if stats.shape[1:] != (len(names_a), len(names_b)):
            raise ValueError(f"{path}: stats shape {stats.shape} does not match names ({len(names_a)}, {len(names_b)})")
        names = [f"{a}_x_{b}" for a in names_a for b in names_b]
        return stats.reshape(n, -1), names

    has_meta = "head_layers" in data.files  # v2
    head_layers = [int(x) for x in data["head_layers"]] if has_meta else [1, 3, 5, 7, 9]
    layer_heads = [int(x) for x in data["layer_heads"]] if has_meta else [0, 2, 4, 6, 8, 10]
    fixed_layer = int(data["fixed_layer"]) if has_meta else 11
    fixed_head = int(data["fixed_head"]) if has_meta else 11
    expected = (len(head_layers), len(layer_heads))
    if stats.shape[1:] != expected:
        if not has_meta and stats.shape[1:] == expected[::-1]:
            print(f"[warn] {os.path.basename(path)}: legacy layout {stats.shape}, transposing")
            stats = stats.swapaxes(1, 2)
        else:
            raise ValueError(f"{path}: stats shape {stats.shape} does not match expected (N, {expected[0]}, {expected[1]})")
    names = [f"l{fixed_layer}-h{h}_x_l{l}-h{fixed_head}" for l in head_layers for h in layer_heads]
    return np.ascontiguousarray(stats).reshape(n, -1), names

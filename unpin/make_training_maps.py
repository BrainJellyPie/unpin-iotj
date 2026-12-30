"""Simulated map sequences for the training of the neural networks. They do not contain real positions.

usage: make_training_maps.py <worker 0 or 1> [sequences in both files together, 7000]"""

import sys, os
import numpy as np, torch
import simulate, marks
from simulate import G
from networks import FAMS
from paths import DATA


def item(seed):
    """sites, twelve statistics, principal components, eight maps, number of maps, interpolator family"""
    rng = np.random.default_rng(seed)
    S, V, (X, lo, hi), m = simulate.sample(rng)
    E = marks.statistics(X, rng)
    Z = X.reshape(len(X), -1)
    Z = Z - Z.mean(0) if len(X) > 1 else Z - Z.mean()
    Vt = np.linalg.svd(Z, full_matrices=False)[2]
    P = np.zeros((8, G * G), np.float32)
    k = min(8, len(Vt))
    P[:k] = Vt[:k] * G
    F = (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-3)
    F = F[np.linspace(0, len(X) - 1, 8).round().astype(int)]
    s = np.full((150, 2), -1, np.float32)
    s[: len(S)] = S
    half = np.float16
    return s, E.astype(half), P.reshape(8, G, G).astype(half), F.astype(half), len(X), FAMS.index(m["fam"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    w = int(sys.argv[1])
    n = (int(sys.argv[2]) if len(sys.argv) > 2 else 7000) // 2
    out = DATA / "simulated"
    os.makedirs(out, exist_ok=True)
    files, family = None, []
    for i in range(n):
        r = item(w * n + i)
        family.append(r[-1])
        if files is None:
            files = [
                np.lib.format.open_memmap(f"{out}/{k}{w}.npy", "w+", np.asarray(a).dtype, (n,) + np.asarray(a).shape)
                for k, a in zip("SEPFT", r)
            ]
        for a, b in zip(files, r):
            a[i] = b
        if i % 100 == 99:
            print(w, i + 1, flush=True)
    for a in files:
        a.flush()
    np.save(f"{out}/fam{w}.npy", np.array(family))

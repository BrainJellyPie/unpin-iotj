"""Twelve statistics of a map sequence that make faint marks of the sensors visible, input of the proposal network"""

import numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_laplace
from grid import G


def locext(M, r):  # M [K,G,G] -> boolean local extremum maps
    x = torch.as_tensor(M)[:, None]
    k = 2 * r + 1
    mx = F.max_pool2d(x, k, 1, r)
    mn = -F.max_pool2d(-x, k, 1, r)
    rg = mx - mn > 1e-5
    return (((x >= mx) | (x <= mn)) & rg)[:, 0].float().numpy()


def virtual(X, K, rng):  # random mixtures of maps = new maps of the same hidden sensors
    T = len(X)
    Z = X.reshape(T, -1)
    Z = Z - Z.mean(0) if T > 1 else Z - Z.mean()
    if T == 1:
        return X
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    u = np.unique(X[0])
    q = np.diff(u)
    q = q[q > 1e-4].min() if (q > 1e-4).any() else 1 / 255
    keep = s > 1.6 * q / np.sqrt(12) * (np.sqrt(Z.shape[1]) + np.sqrt(T))
    keep[0] = True
    B = Vt[keep] * np.sqrt(Z.shape[1])
    return (rng.normal(size=(K, keep.sum())) @ B).reshape(K, G, G).astype(np.float32)


def ring_resid(X, r=3):  # how badly a ring of neighbors explains the center pixel's history
    x = torch.as_tensor(X)[:, None]
    off = [(0, r), (r, 0), (0, -r), (-r, 0), (2, 2), (2, -2), (-2, 2), (-2, -2)]
    xp = F.pad(x, (r,) * 4, mode="replicate")
    N = torch.stack([xp[:, 0, r + a : r + a + G, r + b : r + b + G] for a, b in off], -1)
    y = x[:, 0]
    m = N.mean(-1)
    return ((y - m).pow(2).mean(0).sqrt()).numpy(), ((y - m).abs().amax(0)).numpy()


def statistics(X, rng, K=128):
    sd = X.std((1, 2), keepdims=True) + 1e-3
    Xn = (X - X.mean((1, 2), keepdims=True)) / sd
    sub = Xn if len(X) <= 16 else Xn[np.linspace(0, len(X) - 1, 16).astype(int)]
    log1 = np.abs(np.stack([gaussian_laplace(m, 1.0) for m in sub]))
    log2 = np.abs(np.stack([gaussian_laplace(m, 2.0) for m in sub]))
    V = virtual(X, K, rng)
    gx, gy = np.gradient(sub, axis=(1, 2))
    rr, rm = ring_resid(Xn)
    e1, e3 = locext(V, 1).mean(0), locext(V, 3).mean(0)
    a1, a3 = locext(Xn, 1).mean(0), locext(Xn, 3).mean(0)
    Vn = V / (V.std((1, 2), keepdims=True) + 1e-6)
    vv = Vn[:32]
    lv = np.abs(np.stack([gaussian_laplace(m, 1.0) for m in vv])).mean(0)
    E = np.stack(
        [
            e1,
            e3,
            a1,
            a3,
            np.log1p(20 * log1.mean(0)),
            np.log1p(20 * log1.max(0)),
            np.log1p(20 * log2.mean(0)),
            np.log1p(10 * lv),
            np.log1p(20 * rr),
            np.log1p(10 * rm),
            np.sqrt(gx**2 + gy**2).mean(0),
            np.full((G, G), np.log2(len(X)) / 6),
        ]
    )
    return E.astype(np.float32)

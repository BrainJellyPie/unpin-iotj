"""Differentiable interpolators: hidden sites + unknown readings -> published maps.

A(S, theta) is the P x n matrix that turns n readings into P pixels. Every family below is linear in the readings,
so the readings can be eliminated in closed form and only the sites, the family and its
one to three shape parameters are searched."""

import numpy as np, torch
from scipy.spatial import Delaunay, cKDTree

torch.set_default_dtype(torch.float64)
G = 96
_y, _x = np.mgrid[0:G, 0:G]
PIX = torch.as_tensor(np.stack([_x.ravel(), _y.ravel()], 1).astype(float))

FAMILY = {  # name -> (shape parameters, start values); all parameters live on a log scale
    "idw": (["p"], [2.0]),
    "krige_exp": (["range"], [40.0]),
    "krige_sph": (["range"], [50.0]),
    "krige_gau": (["range"], [35.0]),
    "rbf_lin": ([], []),
    "rbf_mq": (["eps"], [3.0]),
    "tps": ([], []),
    "tin": ([], []),
    "nw": (["bw"], [5.0]),
    "adw": (["p"], [1.5]),  # angular distance weighting over the k nearest sites
    "lok": (["range", "nug"], [40.0, 0.05]),  # ordinary kriging in a moving neighborhood of k sites (exponential)
}


def _cov(name, d, r):
    if name == "krige_exp":
        return torch.exp(-3 * d / r)
    if name == "krige_gau":
        return torch.exp(-3 * (d / r) ** 2)
    x = d / r
    return torch.where(x < 1, 1 - 1.5 * x + 0.5 * x**3, torch.zeros_like(x))


def weights(S, fam, th, k=0, pix=PIX, aspect=None):
    """th: log shape parameters. k > 0 keeps only the k nearest sites of each pixel (IDW)."""
    if aspect is not None:
        a = torch.stack([torch.ones(()), torch.exp(aspect)])
        S, pix = S * a, pix * a
    n = len(S)
    if fam == "tin":
        return _tin(S, pix)
    if fam == "adw":
        return _adw(S, pix, torch.exp(th[0]), k or 5)
    if fam == "lok":
        return _lok(S, pix, torch.exp(th[0]), torch.exp(th[1]), k or 16)
    D2 = ((pix[:, None] - S[None]) ** 2).sum(-1)
    if fam == "idw":
        L = -0.5 * torch.exp(th[0]) * torch.log(D2 + 1e-6)
        if 0 < k < n:
            thr = torch.kthvalue(D2.detach(), k, dim=1, keepdim=True).values
            L = torch.where(D2.detach() <= thr, L, torch.full_like(L, -torch.inf))
        return torch.softmax(L, 1)
    if fam == "nw":
        return torch.softmax(-0.5 * D2 / torch.exp(2 * th[0]), 1)
    D = torch.sqrt(D2 + 1e-12)
    DS = torch.sqrt(((S[:, None] - S[None]) ** 2).sum(-1) + 1e-12)
    if fam.startswith("krige"):
        r = torch.exp(th[0])
        nug = (
            torch.exp(th[1]) if len(th) > 1 else (1e-4 if fam == "krige_gau" else 1e-6)
        )  # with free readings a nugget changes nothing: (K + nug I)^-1 only re-mixes them
        K = _cov(fam, DS, r) + (nug + 1e-6) * torch.eye(n)
        B = _cov(fam, D, r)
    elif fam == "rbf_lin":
        K, B = -DS + 1e-8 * torch.eye(n), -D
    elif fam == "rbf_mq":
        e = torch.exp(2 * th[0])
        K, B = -torch.sqrt(DS**2 + e) + 1e-8 * torch.eye(n), -torch.sqrt(D2 + e)
    elif fam == "tps":
        f = lambda q: 0.5 * q * torch.log(q + 1e-9)
        K, B = f(DS**2) + 1e-8 * torch.eye(n), f(D2)
    if fam == "tps":
        Q, q = torch.cat([torch.ones(n, 1), S / G], 1), torch.cat([torch.ones(len(pix), 1), pix / G], 1)
    else:
        Q, q = torch.ones(n, 1), torch.ones(len(pix), 1)
    m = Q.shape[1]
    A = torch.cat([torch.cat([K, Q], 1), torch.cat([Q.T, torch.zeros(m, m)], 1)], 0)
    return torch.linalg.solve(A, torch.cat([B, q], 1).T)[:n].T


def _nearest(S, pix, k):
    k = min(k, len(S))
    idx = torch.as_tensor(cKDTree(S.detach().numpy()).query(pix.detach().numpy(), k=k)[1]).reshape(len(pix), k)
    return idx


def _adw(S, pix, p, k):
    idx = _nearest(S, pix, k)
    d = S[idx] - pix[:, None]
    r = torch.sqrt((d**2).sum(-1) + 1e-6)
    u = d / r[..., None]
    w = r ** (-p)
    c = 1 - u @ u.transpose(1, 2)
    a = (c @ w[..., None])[..., 0] / (w.sum(1, keepdim=True) - w).clamp(min=1e-9)
    w = w * (1 + a)
    w = w / w.sum(1, keepdim=True)
    return torch.zeros(len(pix), len(S)).scatter(1, idx, w)


def _lok(S, pix, rng, nug, k):
    idx = _nearest(S, pix, k)
    k = idx.shape[1]
    s = S[idx]
    D = torch.sqrt(((s[:, :, None] - s[:, None]) ** 2).sum(-1) + 1e-12)
    d = torch.sqrt(((s - pix[:, None]) ** 2).sum(-1) + 1e-12)
    K = torch.ones(len(pix), k + 1, k + 1)
    K[:, :k, :k] = torch.exp(-3 * D / rng) + (nug + 1e-6) * torch.eye(k)
    K[:, k, k] = 0.0
    b = torch.ones(len(pix), k + 1)
    b[:, :k] = torch.exp(-3 * d / rng)
    return torch.zeros(len(pix), len(S)).scatter(1, idx, torch.linalg.solve(K, b[..., None])[:, :k, 0])


def _tin(S, pix):
    s = S.detach().numpy()
    q = pix.detach().numpy()
    W = torch.zeros(len(q), len(s))
    if len(s) < 4:
        W[torch.arange(len(q)), torch.as_tensor(cKDTree(s).query(q)[1])] = 1.0
        return W
    tri = Delaunay(s, qhull_options="QJ")
    f = tri.find_simplex(q)
    ok = f >= 0
    T = torch.as_tensor(tri.simplices[f[ok]].astype(np.int64))
    P = pix[torch.as_tensor(ok)]
    a, b, c = S[T[:, 0]], S[T[:, 1]], S[T[:, 2]]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    det = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
    l1 = ((b[:, 1] - c[:, 1]) * (P[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (P[:, 1] - c[:, 1])) / det
    l2 = ((c[:, 1] - a[:, 1]) * (P[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (P[:, 1] - c[:, 1])) / det
    i = torch.as_tensor(np.where(ok)[0])
    W = W.index_put((i[:, None].expand(-1, 3), T), torch.stack([l1, l2, 1 - l1 - l2], 1))
    if (~ok).any():
        W = W.index_put(
            (torch.as_tensor(np.where(~ok)[0]), torch.as_tensor(cKDTree(s).query(q[~ok])[1])),
            torch.ones(int((~ok).sum())),
        )
    return W


_SHIFT = {}
BLUR = dict(R=5)


def _shift(
    g, R
):  # R shift matrices with replicated edges: blur = sum_r w_r P_r, applied as a matrix product (much faster than a convolution here)
    if (g, R) not in _SHIFT:
        P = torch.zeros(2 * R + 1, g, g)
        i = torch.arange(g)
        for r in range(-R, R + 1):
            P[r + R, i, (i + r).clamp(0, g - 1)] = 1.0
        _SHIFT[(g, R)] = P
    return _SHIFT[(g, R)]


def blur(A, sig, g=G):  # A [P, n] -> each column blurred as an image
    n = A.shape[1]
    R = BLUR["R"]
    r = torch.arange(-R, R + 1, dtype=torch.float64)
    w = torch.exp(-0.5 * (r / sig) ** 2)
    w = w / w.sum()
    K = torch.tensordot(w, _shift(g, R), 1)
    x = A.T.reshape(n, g, g)
    return ((K @ x) @ K.T).reshape(n, -1).T

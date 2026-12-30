"""Closed-form start for maps drawn with a Gaussian kernel smoother (Nadaraya-Watson).
The weights are a softmax of affine functions of the pixel: w_i(p) ~ exp(p.s_i/b^2 - |s_i|^2/(2 b^2)).
Given the maps: pure pixels -> barycentric mixing proportions -> multinomial regression gives a_i, g_i (up to a common affine function)
-> s_i = B a_i + t with g_i = -B |a_i|^2/2 - a_i.t + c, which is linear in (B, t, c)."""

import numpy as np, torch
from render import PIX, G
from scipy.optimize import minimize

P0 = PIX.numpy()


def rank(X, q):
    Z = X.reshape(len(X), -1).T
    Z = Z - Z.mean(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return Z @ Vt.T, s, int((s > 1.5 * q / np.sqrt(12) * (np.sqrt(Z.shape[0]) + np.sqrt(Z.shape[1]))).sum())


def misfit(X, a, q):
    """how well the sites and the bandwidth of a candidate redraw the maps once the readings are fitted, in color steps"""
    from render import weights

    S = a["S"][((a["S"] > -6) & (a["S"] < G + 5)).all(1)]
    if len(S) < 3:
        return np.inf
    A = weights(
        torch.as_tensor(np.clip(S, -3, G + 2)),
        "nw",
        torch.log(torch.tensor([float(np.clip(a["bw"], 1.0, 20.0))])),
        0,
        pix=PIX[::5],
    ).numpy()
    Y = X.reshape(len(X), -1).T[::5]
    V = np.linalg.lstsq(A, Y, rcond=1e-8)[0]
    return float(np.sqrt(np.median((Y - A @ V) ** 2))) / q


def start(X, q, rmax=60, spread=6):
    """saturated colors at the ends of the legend add a few spurious dimensions, so the counted rank is only an upper limit: candidates with fewer cells are ranked by how well they redraw the maps"""
    Y, s, r = rank(X, q)
    r = min(r, rmax, len(X) - 1)
    R = [_start(Y, m) for m in range(r, max(2, r - spread), -1)]
    R = [a for a in R if a is not None]
    return sorted(R, key=lambda a: misfit(X, a, q))


def start_at_rank(X, q, rmax=60):
    """only the candidate with the counted rank, as in the first-order procedure"""
    Y, _, r = rank(X, q)
    return _start(Y, min(r, rmax, len(X) - 1))


def _start(Y, r, sub=2):
    if r < 3:
        return None
    Y = Y[:, :r]
    H = np.c_[Y, np.full(len(Y), np.abs(Y).max())]  # successive projection on the lifted cloud

    R = H.copy()
    idx = []
    for _ in range(r + 1):
        e = (R**2).sum(1)
        i = int(e.argmax())
        idx.append(i)
        u = R[i] / np.linalg.norm(R[i])
        R = R - np.outer(R @ u, u)
    for _ in range(3):  # exchange passes: enlarge the simplex
        ch = False
        for j in range(r + 1):
            try:
                inv = np.linalg.inv(H[idx])
            except np.linalg.LinAlgError:
                return None
            w = np.abs(H @ inv[:, j])
            i = int(w.argmax())
            if w[i] > 1.02:
                idx[j] = i
                ch = True
        if not ch:
            break
    W = H @ np.linalg.inv(H[idx])
    W = np.clip(W, 1e-5, None)
    W /= W.sum(1, keepdims=True)
    g = (np.arange(G * G).reshape(G, G)[::sub, ::sub]).ravel()
    T = torch.as_tensor(W[g])
    x = torch.as_tensor(P0[g] / G - 0.5)
    n = r + 1

    def f(z):  # squared error: proportions below the color noise must not steer the logits
        z = torch.tensor(z, requires_grad=True)
        a = z[: 2 * n].reshape(n, 2)
        L = torch.softmax(x @ a.T + z[2 * n :], 1)
        l = ((T - L) ** 2).sum(1).mean() + 1e-9 * (a**2).mean()
        l.backward()
        return l.item() * 1e3, z.grad.numpy() * 1e3

    cen = np.stack([(T.numpy()[:, j : j + 1] ** 2 * x.numpy()).sum(0) / (T.numpy()[:, j] ** 2).sum() for j in range(n)])
    best = None  # center of each cell
    for bw in (3.0, 5.0, 8.0):
        k = (G / bw) ** 2
        z0 = np.r_[(k * cen).ravel(), -0.5 * k * (cen**2).sum(1)]
        m = minimize(f, z0, jac=True, method="L-BFGS-B", options=dict(maxiter=400, maxfun=500))
        best = m if best is None or m.fun < best.fun else best
    m = best
    a = m.x[: 2 * n].reshape(n, 2)
    gm = m.x[2 * n :]
    a0 = a.mean(0)
    a = a - a0  # the common affine part is free
    M = np.c_[-0.5 * (a**2).sum(1), -a, np.ones(n)]
    sol, *_ = np.linalg.lstsq(M, gm, rcond=None)
    B, t = sol[0], sol[1:3]
    if not np.isfinite(B) or B <= 0:
        return None
    S = (B * a + t + 0.5) * G
    bw = np.sqrt(B) * G
    res = float(np.std(gm - M @ sol) / (np.std(gm) + 1e-9))
    return dict(S=S, bw=float(bw), n=n, res=res, pure=P0[idx], cen=(cen + 0.5) * G, ls=float(m.fun))

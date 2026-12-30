"""Classical detectors. All receive the true number of sites n."""

import numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_laplace, gaussian_filter
from scipy.optimize import linear_sum_assignment
from grid import G, PIX
from marks import locext, ring_resid


def peaks(h, off=None, thr=0.3, n=None, r=2):
    H = torch.as_tensor(h)[None, None].float()
    m = (F.max_pool2d(H, 2 * r + 1, 1, r) == H)[0, 0].numpy()
    y, x = np.where(m)
    v = h[y, x]
    o = np.argsort(-v)
    y, x, v = y[o], x[o], v[o]
    if n is not None:
        y, x, v = y[:n], x[:n], v[:n]
    else:
        k = v > thr
        y, x, v = y[k], x[k], v[k]
    P = np.stack([x, y], 1).astype(float)
    if off is not None and len(P):
        P = P + np.clip(off[:, y, x].T, -2, 2)
    return P, v


def nms_pick(score, n, r=2.0):
    s = score.copy().ravel()
    out = []
    for _ in range(n):
        i = int(s.argmax())
        out.append(PIX[i])
        s[np.linalg.norm(PIX - PIX[i], axis=1) <= r] = -np.inf
        if not np.isfinite(s.max()):
            break
    return np.array(out)


def norm(X):
    return (X - X.mean((1, 2), keepdims=True)) / (X.std((1, 2), keepdims=True) + 1e-3)


def extrema(X, n, rng):
    return nms_pick(
        locext(norm(X), 2).mean(0) + 1e-3 * np.abs(np.stack([gaussian_laplace(m, 1.5) for m in norm(X)[:16]])).mean(0),
        n,
    )


def log_blob(X, n, rng):
    s = max(
        (np.abs(np.stack([sg**2 * gaussian_laplace(m, sg) for m in norm(X)[:16]])).mean(0) for sg in (1.0, 2.0, 3.0)),
        key=lambda a: a.max() / a.mean(),
    )
    return peaks(s, n=n)[0]


def dog(X, n, rng):
    f = norm(X)[:16]
    s = np.max(
        [
            np.abs(np.stack([gaussian_filter(m, a) - gaussian_filter(m, 1.6 * a) for m in f])).mean(0)
            for a in (0.8, 1.3, 2.0)
        ],
        0,
    )
    return peaks(s, n=n)[0]


def hessian(X, n, rng):
    s = 0
    for m in norm(X)[:16]:
        m = gaussian_filter(m, 1.0)
        gy, gx = np.gradient(m)
        gyy, gyx = np.gradient(gy)
        gxy, gxx = np.gradient(gx)
        s = s + np.maximum(gxx * gyy - gxy * gyx, 0)
    return peaks(s + 1e-9 * rng.random((G, G)), n=n)[0]


def ring(X, n, rng):
    return peaks(ring_resid(norm(X))[0], n=n)[0]


def reduce(X, n):
    Z = X.reshape(len(X), -1).T.astype(float)
    Z = Z - Z.mean(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(n - 1, len(s), int((s > 1e-6 * s[0]).sum()))
    return Z @ Vt[:k].T


def fill(P, X, n, rng):  # fewer maps than sensors: complete with LoG peaks
    if len(P) >= n:
        return P[:n]
    Q = log_blob(X, n + len(P), rng)
    P = list(P)
    for q in Q:
        if len(P) >= n:
            break
        if np.min(np.linalg.norm(np.array(P) - q, axis=1)) > 2:
            P.append(q)
    return np.array(P)


def ppi(X, n, rng, K=2000):
    Z = reduce(X, n)
    c = np.zeros(len(Z))
    for _ in range(10):
        pr = Z @ rng.normal(size=(Z.shape[1], K // 10))
        np.add.at(c, pr.argmax(0), 1)
        np.add.at(c, pr.argmin(0), 1)
    P = nms_pick(c + 1e-9 * rng.random(len(c)), min(n, int((c > 0).sum())))
    return fill(P, X, n, rng)


def spa(X, n, rng):
    R = np.c_[reduce(X, n), np.ones(G * G) * 1e-3]
    P = []
    alive = np.ones(len(R), bool)
    for _ in range(min(n, R.shape[1])):
        q = np.where(alive, (R**2).sum(1), -1)
        i = int(q.argmax())
        P.append(PIX[i])
        u = R[i] / (np.linalg.norm(R[i]) + 1e-12)
        R = R - np.outer(R @ u, u)
        alive &= np.linalg.norm(PIX - PIX[i], axis=1) > 2
    return fill(np.array(P), X, n, rng)


def vca(X, n, rng):
    Z = reduce(X, n)
    k = Z.shape[1]
    Y = np.c_[Z, np.full(len(Z), np.abs(Z).max())]
    A = np.zeros((k + 1, k + 1))
    A[-1, 0] = 1
    P = []
    alive = np.ones(len(Y), bool)
    for j in range(min(n, k + 1)):
        w = rng.normal(size=k + 1)
        f = w - A @ np.linalg.pinv(A) @ w
        f /= np.linalg.norm(f) + 1e-12
        v = np.where(alive, np.abs(Y @ f), -1)
        i = int(v.argmax())
        A[:, j] = Y[i]
        P.append(PIX[i])
        alive &= np.linalg.norm(PIX - PIX[i], axis=1) > 2
    return fill(np.array(P), X, n, rng)


def sivm(X, n, rng):
    Z = reduce(X, n)
    P = []
    d = np.zeros(len(Z))
    i = int((Z**2).sum(1).argmax())
    alive = np.ones(len(Z), bool)
    B = Z - Z[i]
    P.append(PIX[i])
    alive &= np.linalg.norm(PIX - PIX[i], axis=1) > 2
    for _ in range(min(n - 1, Z.shape[1])):
        q = np.where(alive, (B**2).sum(1), -1)
        i = int(q.argmax())
        P.append(PIX[i])
        u = B[i] / (np.linalg.norm(B[i]) + 1e-12)
        B = B - np.outer(B @ u, u)
        alive &= np.linalg.norm(PIX - PIX[i], axis=1) > 2
    return fill(np.array(P), X, n, rng)


def omp(X, n, rng):  # sparse deconvolution with cusp atoms exp(-d/l)
    from scipy.signal import fftconvolve

    f = norm(X)[:12]
    f = np.stack([m - gaussian_filter(m, 6) for m in f])
    r = np.arange(-9, 10)
    a, b = np.meshgrid(r, r)
    K = np.exp(-np.hypot(a, b) / 2.0)
    K = K - K.mean()
    K /= np.linalg.norm(K)
    R = f.copy()
    P = []
    c = np.stack([fftconvolve(m, K, mode="same") for m in R])
    KK = fftconvolve(np.pad(K, 9), K, mode="same")
    alive = np.ones((G, G), bool)
    yy, xx = np.mgrid[0:G, 0:G]
    for _ in range(n):
        s = np.where(alive, (c**2).sum(0), -1)
        y, x = np.unravel_index(s.argmax(), s.shape)
        P.append((x, y))
        alive &= np.hypot(xx - x, yy - y) > 2
        y0, y1, x0, x1 = max(0, y - 18), min(G, y + 19), max(0, x - 18), min(G, x + 19)
        c[:, y0:y1, x0:x1] -= c[:, y, x][:, None, None] * KK[y0 - y + 18 : y1 - y + 18, x0 - x + 18 : x1 - x + 18]
    return np.array(P, float)


def match(P, S, tol=1.5):
    if len(P) == 0:
        return 0.0, 0.0, np.nan
    D = np.linalg.norm(P[:, None] - S[None], axis=2)
    C = np.where(D <= tol, D, 1e3)
    i, j = linear_sum_assignment(C)
    ok = D[i, j] <= tol
    p, r = ok.sum() / len(P), ok.sum() / len(S)
    return (2 * p * r / (p + r) if p + r else 0.0), r, (D[i, j][ok].mean() if ok.any() else np.nan)


CLASSIC = dict(
    LocalExtrema=extrema,
    LoG=log_blob,
    DoG=dog,
    HessianDet=hessian,
    RingResidual=ring,
    PPI=ppi,
    SPA=spa,
    VCA=vca,
    SIVM=sivm,
    SparseDeconv=omp,
)

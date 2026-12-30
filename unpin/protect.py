"""Protections of a published map. Each of them returns the T x G x G values that are colored."""

import numpy as np
import drawing
from render import G
from scipy.ndimage import gaussian_filter


def weight_matrix(S, render):
    """linear interpolators: one unit map for each site"""
    return drawing.RENDER[render][0](np.asarray(S), np.eye(len(S))).reshape(len(S), -1).T


def draw(S, V, render):
    return drawing.RENDER[render][0](S, V)


def relocate(S, R, rng, inner=0.0, mind=1.0):
    """one new place for each site, uniform in the disk of radius R around it or, with inner > 0, in the ring between
    inner * R and R; it is drawn again if it leaves the map or lies within one pixel of another new place"""
    out = []
    for s in S:
        for _ in range(500):
            a = rng.uniform(0, 2 * np.pi)
            r = R * np.sqrt(rng.uniform(inner**2, 1.0) if inner else rng.random())
            p = s + r * np.array([np.cos(a), np.sin(a)])
            free = not out or np.min(np.linalg.norm(np.array(out) - p, axis=1)) > mind
            if (p > 0.5).all() and (p < G - 1.5).all() and free:
                break
        out.append(p)
    return np.array(out)


def laplace(S, R, rng):
    """planar Laplace displacement with the mean length 2R/3 of a uniform disk of radius R, then the closest point of the map"""
    m = 2 * R / 3
    t = rng.uniform(0, 2 * np.pi, len(S))
    r = rng.gamma(2.0, m / 2, len(S))
    return np.clip(S + np.c_[r * np.cos(t), r * np.sin(t)], 0.5, G - 1.5)


def fit_readings(D, M, render, ridge=1e-6):
    """readings at the substitute sites D that reproduce the true maps M as closely as possible"""
    A = weight_matrix(D, render)
    C = A.T @ A
    return np.linalg.solve(C + ridge * np.trace(C) / len(C) * np.eye(len(C)), A.T @ M.reshape(len(M), -1).T).T


def grid(m):
    k = max(2, int(np.floor(np.sqrt(m))))
    l = max(2, m // k)
    gx, gy = (np.arange(l) + 0.5) / l * G - 0.5, (np.arange(k) + 0.5) / k * G - 0.5
    return np.array([(x, y) for y in gy for x in gx])


def publish(name, a, S, V, M, render, rng):
    """name, strength, sites, readings (T x n), true maps; returns the released values and the sites behind them"""
    fitted = lambda D: (draw(D, fit_readings(D, M, render), render), D)
    if name in ("none", "coarse colors"):  # coarse colors are a property of the legend
        return M, S
    if name == "blur":
        return np.stack([gaussian_filter(m, a, mode="nearest") for m in M]), S
    if name == "noise":
        return M + rng.normal(0, a * M.std(), M.shape), S
    if name == "kernel smoothing":
        return drawing.r_nw(S, V, a), S
    if name == "aggregation":
        from scipy.cluster.vq import kmeans2

        k = max(3, int(round(len(S) / a)))
        c, l = kmeans2(S, k, minit="++", seed=int(rng.integers(1 << 30)))
        u = [j for j in range(k) if (l == j).any()]
        sites = np.array([S[l == j].mean(0) for j in u])
        return draw(sites, np.stack([V[:, l == j].mean(1) for j in u], 1), render), S
    if name == "moved sites":
        D = relocate(S, a, rng)
        return draw(D, V, render), D
    if name == "decoys":
        return fitted(relocate(S, a, rng))
    if name == "ring decoys":
        return fitted(relocate(S, a, rng, inner=0.5))
    if name == "laplace moved":
        D = laplace(S, a, rng)
        return draw(D, V, render), D
    if name == "laplace fitted":
        return fitted(laplace(S, a, rng))
    if name == "grid":
        return fitted(grid(max(4, int(round(a * len(S))))))
    raise ValueError(name)

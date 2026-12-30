"""Simulated maps for the training: sites -> interpolator -> color legend -> (JPEG) image -> intervals of the values."""

import io, numpy as np, torch
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib

matplotlib.use("Agg")
from matplotlib import colormaps
from render import weights, G

INF = 1e6
CM = ["viridis", "jet", "RdYlGn_r", "Spectral_r", "turbo", "YlOrRd", "plasma", "coolwarm"]


def layout(rng, n, mind=2.6):
    k = rng.integers(1, 6)
    c = rng.uniform(10, G - 10, (k, 2))
    s = rng.uniform(6, 26)
    f = rng.uniform(0.2, 1.0)
    out = np.zeros((0, 2))
    t = 0
    while len(out) < n and t < 400:
        t += 1
        m = 64
        u = rng.uniform(1, G - 2, (m, 2))
        q = c[rng.integers(0, k, m)] + rng.normal(0, s, (m, 2))
        p = np.where((rng.random(m) < f)[:, None], u, q)
        for a in p:
            if (a < 1).any() or (a > G - 2).any():
                continue
            if len(out) and ((out - a) ** 2).sum(1).min() < mind**2:
                continue
            out = np.vstack([out, a])
            if len(out) == n:
                break
    return out


def values(rng, S, T):
    n = len(S)
    D = np.linalg.norm(S[:, None] - S[None], axis=2) / G
    z = np.zeros((T, n))
    for l, w in ((rng.uniform(0.3, 0.9), 1.0), (rng.uniform(0.05, 0.25), rng.uniform(0, 0.8))):
        L = np.linalg.cholesky(np.exp(-((D / l) ** rng.uniform(1, 1.9))) + 1e-5 * np.eye(n))
        rho = rng.uniform(0.5, 0.97)
        e = rng.normal(size=n)
        for t in range(T):
            e = rho * e + np.sqrt(1 - rho**2) * rng.normal(size=n)
            z[t] += w * (L @ e)
    c = np.cumsum(rng.normal(0, 0.3, T))
    v = (
        z
        + c[:, None] * rng.uniform(0, 1.2)
        + rng.normal(0, rng.uniform(0.05, 0.5), (1, n))
        + rng.normal(0, rng.uniform(0.03, 0.4), (T, n))
    )
    v = v + (rng.random((T, n)) < 0.01) * rng.exponential(2, (T, n))
    u = rng.random()
    if u < 0.4:
        return np.exp(0.5 * v)
    if u < 0.55:
        return np.maximum(v - rng.uniform(-0.5, 0.8), 0.0) ** 1.5  # rain-like field with exact zeros
    return v


KINDS = dict(idw=0.30, adw=0.07, krige=0.22, lok=0.06, rbf=0.07, tps=0.06, tin=0.08, nw=0.14)


def interpolator(rng, kinds=KINDS):
    q = np.array(list(kinds.values()))
    f = str(rng.choice(list(kinds), p=q / q.sum()))
    k = 0
    if f == "idw":
        th = [rng.uniform(1.0, 4.0)]
        k = int(rng.choice([0, 0, 5, 8, 10, 12, 12, 15, 20]))
    elif f == "adw":
        th = [rng.uniform(1.0, 3.0)]
        k = int(rng.choice([5, 6, 8, 10]))
    elif f == "krige":
        f = "krige_" + str(rng.choice(["exp", "sph", "gau"], p=[0.42, 0.42, 0.16]))
        th = [float(np.exp(rng.uniform(np.log(5.0), np.log(110.0)))), float(rng.choice([1e-5, rng.uniform(0.01, 0.3)]))]
    elif f == "lok":
        th = [float(np.exp(rng.uniform(np.log(8.0), np.log(110.0)))), float(rng.choice([1e-5, rng.uniform(0.01, 0.2)]))]
        k = int(rng.choice([8, 12, 16]))
    elif f == "rbf":
        f = str(rng.choice(["rbf_lin", "rbf_mq"]))
        th = [rng.uniform(1.0, 6.0)] if f == "rbf_mq" else []
    elif f == "nw":
        th = [rng.uniform(2.5, 9.0)]
    else:
        th = []
    return f, th, k


def draw(S, V, fam, th, k=0, jit=None):
    if jit is not None:
        return np.concatenate(
            [
                draw(S, v[None], fam, [float(np.clip(th[0] * np.exp(j), 3.0, 400.0))] + list(th[1:]), k)
                for v, j in zip(V, jit)
            ]
        )  # variogram fitted anew to every map
    with torch.no_grad():
        W = weights(torch.as_tensor(S), fam, torch.log(torch.as_tensor(np.array(th, float))), k)
    return (W.numpy() @ V.T).T.reshape(-1, G, G)


STYLE = ("layer", "web", "bands")


def style(rng, kind=None):
    kind = str(rng.choice(STYLE, p=[0.35, 0.45, 0.2])) if kind is None else kind
    if kind == "layer":
        return dict(kind=kind, levels=256, blur=float(rng.choice([0, 0, 0.5])), jpeg=0, cmap="viridis")
    if kind == "web":
        return dict(
            kind=kind,
            levels=int(rng.choice([10, 12, 16, 20, 32, 256])),
            blur=float(rng.choice([0, 0.5, 0.9, 1.2])),
            jpeg=int(rng.choice([0, 0, 75, 85, 95])),
            cmap=str(rng.choice(CM)),
        )
    return dict(
        kind=kind,
        levels=int(rng.choice([6, 7, 8])),
        blur=float(rng.choice([0, 0.5, 0.9])),
        jpeg=int(rng.choice([0, 85, 95])),
        cmap=str(rng.choice(["RdYlGn_r", "Spectral_r", "viridis", "YlOrRd"])),
    )


def publish(M, st, rng):
    """T x G x G values -> center, lower and upper end of the color interval of each pixel in legend units (0..1). Values beyond the legend saturate."""
    M = np.stack([gaussian_filter(m, st["blur"], mode="nearest") for m in M]) if st["blur"] else M
    a, b = np.percentile(M, 0.2), np.percentile(M, 99.8)
    b = max(b, a + 1e-9)
    L = st["levels"]
    if st["kind"] == "bands":  # unequal bands, as in an air-quality index
        w = np.sort(rng.dirichlet(np.ones(L) * 6)) if rng.random() < 0.7 else np.ones(L) / L
        e = np.concatenate([[0], np.cumsum(w)])
        e = 0.5 * e + 0.5 * np.quantile((M - a) / (b - a), np.linspace(0, 1, L + 1)).clip(0, 1)
        e = np.maximum.accumulate(e + 1e-6 * np.arange(L + 1))
    else:
        e = np.linspace(0, 1, L + 1)
    X = (M - a) / (b - a)
    idx = np.clip(np.searchsorted(e, X, side="right") - 1, 0, L - 1)
    c = 0.5 * (e[1:] + e[:-1])
    lo = e[:-1].copy()
    hi = e[1:].copy()
    lo[0] = -INF
    hi[-1] = INF
    if st["jpeg"]:  # a real image: legend colors, 4 x magnification, JPEG, color look-up against the legend
        pal = (colormaps[st["cmap"]]((np.arange(L) + 0.5) / L)[:, :3] * 255).round().astype(np.uint8)
        out = np.empty_like(idx)
        P = pal.astype(np.int32)
        for t in range(len(idx)):
            im = np.repeat(np.repeat(pal[idx[t]], 4, 0), 4, 1)
            bf = io.BytesIO()
            Image.fromarray(im).save(bf, "JPEG", quality=st["jpeg"])
            bf.seek(0)
            y = np.asarray(Image.open(bf).convert("RGB")).astype(np.int32)
            y = (y[1::4, 1::4] + y[2::4, 1::4] + y[1::4, 2::4] + y[2::4, 2::4]) // 4
            q = y.reshape(-1, 3)
            d2 = (q**2).sum(1)[:, None] - 2 * q @ P.T + (P**2).sum(1)
            out[t] = d2.argmin(1).reshape(G, G)
        idx = out
    return c[idx].astype(np.float32), lo[idx], hi[idx], dict(edges=e, a=float(a), b=float(b))


def sample(rng, T=None, n=None, kinds=KINDS, st=None):
    n = int(np.exp(rng.uniform(np.log(5), np.log(140)))) if n is None else n
    T = int(rng.choice([1, 2, 4, 8, 12, 24, 48], p=[0.12, 0.1, 0.14, 0.16, 0.16, 0.2, 0.12])) if T is None else T
    S = layout(rng, n)
    V = values(rng, S, T)
    fam, th, k = interpolator(rng, kinds)
    st = style(rng, st)
    jit = rng.normal(0, 0.9, T) if fam.startswith("krige") and rng.random() < 0.45 else None
    X, lo, hi, leg = publish(draw(S, V, fam, th, k, jit), st, rng)
    return S, V, (X, lo, hi), dict(jit=jit is not None, fam=fam, th=[float(a) for a in th], k=k, T=T, n=len(S), **st)

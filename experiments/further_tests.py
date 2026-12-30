"""Smaller tests. Further argument: scale, close_sensors, more_cities, or pixel_size"""

import pickle
from common import *

nets = testset.networks()
STYLES = list(drawing.STYLES)


def scale():
    """maps drawn on a linear or a logarithmic scale and read on both; the edge mismatch selects the scale"""

    def convert(lo, hi, g):
        F = lambda a: np.where(np.abs(a) < 1e5, g(np.clip(a, -50, 50)), a)
        lo, hi = F(lo), F(hi)
        a, b = np.abs(lo) < 1e5, np.abs(hi) < 1e5
        q = np.median((hi - lo)[a & b])
        X = np.where(a & b, 0.5 * (lo + hi), np.where(a, lo + 0.5 * q, hi - 0.5 * q))
        return X.astype(np.float32), lo, hi

    idx = [int(q.stem) for q in sorted((RESULTS / "ablation").glob("*.json"))]
    L = [f for f in (testset.sequence(i, nets) for i in idx) if f["log"]][:8]
    for f, drawn in cases([(f, s) for f in L for s in ("log", "linear")]):
        for read in ("log", "linear"):
            p = path("scale", f"{f['i']:03d}_{drawn}_{read}")
            if p.exists():
                continue
            rng = np.random.default_rng(930000 + f["i"])
            X, lo, hi, leg = drawing.make(f["S"], f["V"], f["render"], f["style"], rng, drawn == "log")
            a, b = leg["a"], leg["b"]
            if read != drawn:  # legend values on the other scale, in the unit range
                if drawn == "log":
                    v0, v1 = np.expm1(a), np.expm1(b)
                    g = lambda u: (np.expm1(a + (b - a) * u) - v0) / (v1 - v0)
                else:
                    v0, v1 = np.log1p(max(a, 0)), np.log1p(b)
                    g = lambda u: (np.log1p(np.maximum(a + (b - a) * u, 0)) - v0) / (v1 - v0)
                X, lo, hi = convert(lo, hi, g)
            meta = dict(
                i=f["i"], net=f["net"], render=f["render"], style=f["style"], n=len(f["S"]), drawn=drawn, read=read
            )
            save(p, dict(meta=meta, **summary(unpin(X, lo, hi), f["S"])))


def close_sensors():
    """no minimum distance between the sensors, only identical positions are merged"""
    for i in cases(range(15)):
        p = path("close_sensors", f"{i:02d}")
        if p.exists():
            continue
        nm, V, pos, log = nets[(i * 7 + 2) % len(nets)]
        rng = np.random.default_rng(920000 + i)
        S, v, _ = drawing.cut(V, pos, rng, T=24, nmax=40, mind=0.05, std=0.2 if log else 0.1)
        rn, sty = FIVE[i % 5], STYLES[(i // 5) % 3]
        X, lo, hi, _ = drawing.make(S, v, rn, sty, rng, log)
        D = np.linalg.norm(S[:, None] - S[None], axis=2) + 99 * np.eye(len(S))
        meta = dict(i=i, net=nm, render=rn, style=sty, n=len(S), neighbor=D.min(1).round(3).tolist())
        save(p, dict(meta=meta, **evaluate(X, lo, hi, S, neural=["UTAE", "HRNet"])))


def more_cities():
    """ten further cities with three sequences each"""
    C, chosen = pickle.load(open(DATA / "networks/extra.pkl", "rb")), []
    for k, name in enumerate(C):
        c = [drawing.cut(*C[name], np.random.default_rng(900000 + 100 * k + j), T=24, std=0.2) for j in range(3)]
        if all(a is not None for a in c):
            chosen.append((name, c))
        if len(chosen) == 10:
            break
    for m, j in cases([(m, j) for j in range(3) for m in range(len(chosen))]):
        i = 3 * m + j
        p = path("more_cities", f"{i:02d}")
        if p.exists():
            continue
        name, c = chosen[m]
        S, v, _ = c[j]
        rn, sty = FIVE[i % 5], STYLES[(i // 5) % 3]
        X, lo, hi, _ = drawing.make(S, v, rn, sty, np.random.default_rng(910000 + i), True)
        save(p, dict(meta=dict(i=i, net=name, render=rn, style=sty, n=len(S)), **evaluate(X, lo, hi, S, classic=True)))


def pixel_size():
    """the same sensors drawn with pixels of 189 m and of 94.5 m"""
    cities = [n for n in nets if n[3]]
    for i in cases(range(10)):
        nm, V, pos, log = cities[(2 * i + 1) % len(cities)]
        K = [c for c in V.columns if c in pos]
        Q = np.array([pos[c] for c in K])
        count = lambda x, y: (np.abs(Q - np.array([x, y])) < 22.5).all(1).sum()
        _, x, y = max((count(x, y), x, y) for x in range(24, 73, 4) for y in range(24, 73, 4))
        c0 = np.array([x, y], float)
        half = {c: (np.array(pos[c]) - c0) * 2 + 47.5 for c in K if (np.abs(np.array(pos[c]) - c0) < 22.5).all()}
        rng = np.random.default_rng(940000 + i)
        S, v, _ = drawing.cut(V[list(half)], half, rng, T=24, nmax=20, mind=6.0, std=0.2)
        rn = ("IDW", "Kriging, spherical")[i % 2]
        for tag, P, px in (("large", (S - 47.5) / 2 + 47.5, 1.0), ("small", S, 0.5)):
            p = path("pixel_size", f"{i:02d}_{tag}")
            if p.exists():
                continue
            X, lo, hi, _ = drawing.make(P, v, rn, "16 colors", np.random.default_rng(941000 + i), log)
            save(p, dict(meta=dict(i=i, net=nm, render=rn, n=len(P), px=px), **evaluate(X, lo, hi, P, neural=["UTAE"])))


for name in ARGS or ("scale", "close_sensors", "more_cities", "pixel_size"):
    globals()[name]()

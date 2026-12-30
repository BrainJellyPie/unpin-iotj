"""Attack on protected maps. The attacker knows the protection and its strength.

Networks 1 to 6 with all protections, networks 7 to 18 with four of them."""

from scipy.spatial.distance import cdist
from common import *

GRID = [("none", 0)]
GRID += [("coarse colors", a) for a in (32, 16, 8, 5)]
GRID += [("blur", a) for a in (0.8, 1.6, 3.0, 6.0)]
GRID += [("noise", a) for a in (0.02, 0.1, 0.3)]
GRID += [("kernel smoothing", a) for a in (3.0, 5.0, 8.0, 12.0)]
GRID += [("aggregation", a) for a in (2, 3, 5)]
GRID += [(k, a) for k in ("moved sites", "decoys") for a in (2.0, 4.0, 8.0, 12.0)]
GRID += [("laplace moved", 4.0), ("laplace fitted", 4.0), ("ring decoys", 4.0), ("ring decoys", 8.0)]
GRID += [("grid", a) for a in (0.5, 1.0, 2.0, 4.0)]
FURTHER = [("none", 0), ("coarse colors", 5), ("moved sites", 4.0), ("decoys", 4.0)]


def prediction_error(name, a, S, L, M, rn, u):
    """root mean square difference between the readings of a sensor and the maps drawn without it: true and protected maps.
    With coarse colors, both are read from the legend: 256 colors and the coarse ones"""
    e0, e1 = [], []
    for i in range(len(S)):
        k = np.arange(len(S)) != i
        x, y = np.clip(S[i].round().astype(int), 0, 95)
        m0 = protect.draw(S[k], L[:, k], rn)
        if name == "coarse colors":
            low, high = np.percentile(M, 0.2), np.percentile(M, 99.8)
            color = lambda m, n: low + (np.clip(np.floor((m - low) / (high - low) * n), 0, n - 1) + 0.5) / n * (
                high - low
            )
            v0, v1 = color(m0[:, y, x], 256), color(m0[:, y, x], a)
        else:
            m1, _ = protect.publish(name, a, S[k], L[:, k], m0, rn, np.random.default_rng(1000 + u * 100 + i))
            v0, v1 = m0[:, y, x], m1[:, y, x]
        e0.append((v0 - L[:, i]) ** 2)
        e1.append((v1 - L[:, i]) ** 2)
    return float(np.sqrt(np.mean(e0))), float(np.sqrt(np.mean(e1)))


nets = testset.networks()
jobs = [(d, u) for u in range(1, 7) for d in GRID] + [(d, u) for u in range(7, 19) for d in FURTHER]
for (d, a), u in cases(jobs):
    p = path("protections", f"{d.replace(' ', '_')}_{a}_{u}")
    if p.exists():
        continue
    nm, S, L, rn, M = protected(u, nets)
    rng = np.random.default_rng(u)
    D, sites = protect.publish(d, a, S, L, M, rn, rng)
    style = dict(FINE, kind="web", levels=a) if d == "coarse colors" else FINE
    X, lo, hi, leg = simulate.publish(D, style, rng)
    if d == "noise":  # the attacker widens each interval by the noise
        w = 1.5 * a * M.std() / (leg["b"] - leg["a"])
        lo, hi = np.where(np.abs(lo) < 1e5, lo - w, lo), np.where(np.abs(hi) < 1e5, hi + w, hi)
    o = unpin(X, lo, hi, blur0=a if d == "blur" else None)
    P = o["final"]
    shown = leg["a"] + (leg["b"] - leg["a"]) * X if d == "coarse colors" else D
    e0, e1 = prediction_error(d, a, S, L, M, rn, u)
    near = cdist(P, S).min(0) if len(P) else np.full(len(S), 99.0)
    r = dict(
        meta=dict(protection=d, strength=a, u=u, net=nm, render=rn, n=len(S)), near=near.round(4).tolist(),
        distortion=float(np.sqrt(((shown - M) ** 2).mean()) / M.std()), error_true=e0, error=e1,
        substitutes_found=float((cdist(P, sites).min(0) < 1.5).mean()) if len(P) else 0.0,
        fam=o["fam"], mismatch=o["viol"] / o["iota"], outside=o["viol"], ok=bool(o["ok"]),
    )  # fmt: skip
    save(p, r)
    print(
        "  within one pixel %.2f, distortion %.3f, prediction %+.1f %%"
        % ((near < 1).mean(), r["distortion"], 100 * (e1 / e0 - 1))
    )

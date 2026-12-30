"""An attacker who trains a regression on protected simulated maps with known sites to predict the offset of each site,
and other networks that lead to exactly the same released maps"""

from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *


def features(D, M, U, R):
    """map on three rings around a released site, and the readings of its four closest neighbors"""
    a = np.arange(12) * np.pi / 6
    Z, dd, out = (M - M.mean(0)) / M.std(), cdist(D, D), []
    value = lambda p: np.stack([map_coordinates(z, [p[:, 1], p[:, 0]], order=1, mode="nearest") for z in Z], 0)
    for i, d in enumerate(D):
        c, f = value(d[None])[:, 0], []
        for r in (0.5 * R, R, 1.8 * R):
            v = value(d + r * np.c_[np.cos(a), np.sin(a)]) - c[:, None]
            f += [np.sqrt((v**2).mean(0)), (v * c[:, None]).mean(0), np.abs(v).max(0)]
        j = np.argsort(dd[i])[1:5]
        u = U - U.mean(0)
        f += [((D[j] - d) / R).ravel(), [np.corrcoef(u[:, i], u[:, k])[0, 1] for k in j]]
        f += [[u[:, k].std() / (u[:, i].std() + 1e-9) for k in j]]
        out.append(np.concatenate(f))
    return np.nan_to_num(np.array(out), posinf=0, neginf=0)


def protected_networks(kind, N, R):
    r = np.random.default_rng(1)
    X, Y, group = [], [], []
    for b in range(N):
        S = simulate.layout(r, int(r.integers(12, 30)), 4.0)
        V = simulate.values(r, S, 24)
        M = protect.draw(S, V, "IDW")
        D = protect.relocate(S, R, r)
        U = protect.fit_readings(D, M, "IDW") if kind == "decoys" else V
        X.append(features(D, protect.draw(D, U, "IDW"), U, R))
        Y.append((S - D) / R)
        group += [b] * len(S)
    return np.concatenate(X), np.concatenate(Y), np.array(group)


def equivalent_networks():
    """for 30 random networks, other sites in the disks with readings that reproduce the released maps"""
    r, out = np.random.default_rng(5), []
    for _ in range(30):
        S = simulate.layout(r, int(r.integers(10, 27)), 3.0)
        V = simulate.values(r, S, 24)
        for rn in ("IDW", "Thin-plate spline"):
            M = protect.draw(S, V, rn)
            D = protect.relocate(S, 4.0, r)
            U = protect.fit_readings(D, M, rn, 1e-12)
            A = protect.weight_matrix(D, rn)
            released = A @ U.T
            S2 = protect.relocate(D, 4.0, r)
            G2 = np.linalg.lstsq(A, protect.weight_matrix(S2, rn), rcond=None)[0]
            V2 = np.linalg.solve(G2, U.T)
            change = float(np.abs(A @ (G2 @ V2) - released).max() / released.std())
            out.append(
                dict(render=rn, condition=float(np.linalg.cond(G2)), change=change, spread=float(V2.std() / V.std()))
            )
    return out


p = path(".", "trained_attacker")
r = dict(equivalent=equivalent_networks())
for R in (4.0, 8.0):
    for kind in ("decoys", "moved sites"):
        X, Y, g = protected_networks(kind, 700, R)
        test = g >= 560
        fit = lambda k: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, random_state=0).fit(
            X[~test], Y[~test, k]
        )
        P = np.stack([fit(k).predict(X[test]) for k in (0, 1)], 1)
        e0, e1 = np.linalg.norm(Y[test], axis=1), np.linalg.norm(Y[test] - P, axis=1)
        r2 = 1 - ((Y[test] - P) ** 2).sum() / ((Y[test] - Y[~test].mean(0)) ** 2).sum()
        r[f"{kind}|{R:.0f}"] = dict(
            r2=float(r2), before=float(e0.mean()), after=float(e1.mean()),
            found_before=float((e0 * R < 1).mean()), found_after=float((e1 * R < 1).mean()), n=int(test.sum()),
        )  # fmt: skip
        print(kind, R, r[f"{kind}|{R:.0f}"], flush=True)
json.dump(r, open(p, "w"))

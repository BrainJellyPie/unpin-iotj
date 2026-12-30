"""Decoys and moved sites against an attacker who also knows how the readings of two sensors depend on their distance.

The true sites are estimated by maximum a posteriori from 24, 240, or 2400 released maps, with a normal or a uniform
prior within the disk. The covariance is exponential with an unknown range and nugget."""

import torch
from common import *

torch.set_default_dtype(torch.float64)
G = 96
_g = torch.arange(G, dtype=torch.float64)
PIX = torch.stack(torch.meshgrid(_g, _g, indexing="xy"), -1).reshape(-1, 2)
COUNTS = (24, 240, 2400)


def idw(S):
    a = 1 / (((PIX[:, None] - S[None]) ** 2).sum(-1) + 1e-9)
    return a / a.sum(1, keepdim=True)


def tps(S):
    n, one = len(S), torch.ones(len(S), 1)
    phi = lambda d2: 0.5 * d2 * torch.log(d2 + 1e-12)
    K = phi(((S[:, None] - S[None]) ** 2).sum(-1))
    Q = torch.cat([one, S / 50.0], 1)
    M = torch.cat([torch.cat([K, Q], 1), torch.cat([Q.T, torch.zeros(3, 3)], 1)])
    F = torch.cat([phi(((PIX[:, None] - S[None]) ** 2).sum(-1)), torch.ones(len(PIX), 1), PIX / 50.0], 1)
    return torch.linalg.solve(M, F.T).T[:, :n]


WEIGHTS = {"IDW": idw, "Thin-plate spline": tps}


def records(V, pos, rng, log, T, nmax=26):
    """sensors with a long common record that are at least three pixels apart"""
    for _ in range(60):
        L = min(len(V), 9000)
        t0 = int(rng.integers(0, max(1, len(V) - L)))
        B = V.iloc[t0 : t0 + L]
        ok = B.notna().mean() > 0.9
        md = B.median()
        ok &= (md <= 5 * md[ok].median()) & (B.std() > 0.1) if ok.any() else ok
        keep, Q = [], []
        for c in rng.permutation(B.columns[ok]):
            q = np.asarray(pos[c], float)
            close = Q and np.min(np.linalg.norm(np.array(Q) - q, axis=1)) < 3
            if (q < 1.5).any() or (q > G - 2.5).any() or close:
                continue
            if B[keep + [c]].notna().all(axis=1).sum() < T:
                continue
            keep.append(c)
            Q.append(q)
            if len(keep) == nmax:
                break
        if len(keep) >= 10:
            X = testset.scale(B[keep].dropna().values, log)
            X = X[X.std(1) > 1e-3]
            if len(X) >= T:
                return np.array(Q), X
    return None


def estimate(U, D, R, rn, weight, moved, normal=True):
    """U (T x n): readings at the released sites D. moved: the readings are the true ones, otherwise they are fitted"""
    n, T = len(D), len(U)
    D, U, one = torch.tensor(D), torch.tensor(U), torch.ones(n, 1)
    pinv = None if moved else torch.linalg.pinv(WEIGHTS[rn](D))

    def loss(z, th):
        o = R * z / torch.sqrt(1 + (z**2).sum(1, keepdim=True))  # offset within the disk
        S = D + o
        d = torch.sqrt(((S[:, None] - S[None]) ** 2).sum(-1) + 1e-12)
        C = torch.exp(-d / torch.exp(th[0])) + (torch.exp(th[1]) + 1e-9) * torch.eye(n)
        if not moved:
            g = pinv @ WEIGHTS[rn](S)
            C = g @ C @ g.T
        C = C + 1e-8 * torch.trace(C) / n * torch.eye(n)
        c, bad = torch.linalg.cholesky_ex(C)
        if bad > 0:
            return (z**2).sum() * 0 + 1e12, S
        u = torch.linalg.solve_triangular(c, U.T, upper=False)
        e = torch.linalg.solve_triangular(c, one, upper=False)[:, 0]
        ee = (e**2).sum()
        q = (u**2).sum(0) - (e @ u) ** 2 / ee  # the mean of each map is free
        v = 0.5 * (n - 1) * torch.log(q).sum() + T * torch.log(torch.diagonal(c)).sum() + 0.5 * T * torch.log(ee)
        return weight * v + (2 * (o**2).sum() / R**2 if normal else 0.0), S

    best, rng = None, np.random.default_rng(0)
    for sd in (0.05, 0.5):  # two starts
        z = torch.tensor(rng.normal(0, sd, (n, 2)), requires_grad=True)
        th = torch.tensor([np.log(20.0), np.log(0.3)], requires_grad=True)
        opt = torch.optim.LBFGS(
            [z, th], max_iter=120, history_size=30, line_search_fn="strong_wolfe", tolerance_change=1e-9
        )

        def closure():
            opt.zero_grad()
            f = loss(z, th)[0]
            f.backward()
            return f

        try:
            opt.step(closure)
            f, S = loss(z, th)
        except Exception:
            continue
        if torch.isfinite(f) and (best is None or f.item() < best[0]):
            best = (f.item(), S.detach().numpy())
    return None if best is None else best[1]


def simulated(S, T, rng, length=20.0, nugget=0.1):
    d = np.linalg.norm(S[:, None] - S[None], axis=2)
    return rng.normal(size=(T, len(S))) @ np.linalg.cholesky(np.exp(-d / length) + nugget * np.eye(len(S))).T


nets = testset.networks()
for u, R, rn in cases([(u, R, rn) for u in range(12) for R in (4.0, 8.0) for rn in WEIGHTS]):
    p = path("correlation_attacker", f"{u:02d}_{rn[:3]}_{R:.0f}")
    if p.exists():
        continue
    nm, V, pos, log = nets[(u * 2) % len(nets)]
    c = records(V, pos, np.random.default_rng(960000 + u), log, max(COUNTS))
    if c is None:
        save(p, dict(skip=True))
        continue
    S, X = c
    rng = np.random.default_rng(961000 + u)
    D = protect.relocate(S, R, rng)
    fit = (
        torch.linalg.pinv(WEIGHTS[rn](torch.tensor(D))) @ WEIGHTS[rn](torch.tensor(S))
    ).numpy()  # true to fitted readings
    share = lambda P: (np.linalg.norm(P - S, axis=1) / R).tolist()  # distances to the true sites in units of R
    r = dict(meta=dict(u=u, net=nm, render=rn, R=R, n=len(S)), before=share(D))
    for source in ("real", "simulated"):
        Y = X[np.sort(rng.permutation(len(X))[: max(COUNTS)])] if source == "real" else simulated(S, max(COUNTS), rng)
        for T in COUNTS:
            y = Y[np.linspace(0, len(Y) - 1, T).round().astype(int)]
            y = y - y.mean(0) if source == "real" else y  # constant differences between the stations are removed
            for kind, U in (("decoys", y @ fit.T), ("moved sites", y)):
                w = ((1.0, 0.1, 0.01) if kind == "decoys" else (0.1,)) if source == "real" else (1.0,)
                for weight in w:  # weight of the likelihood: hours that follow each other are not independent
                    P = estimate(U, D, R, rn, weight, kind != "decoys")
                    if P is not None:
                        r[f"{source}|{T}|{kind}|{weight}"] = share(P)
                if source == "real":  # the estimate does not depend on the weight with a uniform prior
                    P = estimate(U, D, R, rn, 24 / T, kind != "decoys", normal=False)
                    if P is not None:
                        r[f"uniform|{T}|{kind}"] = share(P)
    save(p, r)

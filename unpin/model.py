"""Model of a map sequence and first-order fit. A published color only says that the value lies in an interval [lo, hi],
so the sequence is a set of intervals. Each step (1) eliminates the readings in closed form, (2) moves every pixel to the
closest value its color allows, (3) takes a gradient step on sites, interpolator shape and blur."""

import numpy as np, torch
from render import *
from scipy.spatial import QhullError

INF = 1e6
SB = dict(max=1.7)
CORR = 12.0  # neighboring pixels share their rounding error: effective number of independent pixels = P / CORR
PX2 = PIX.reshape(G, G, 2)[::2, ::2].reshape(-1, 2)


def solveV(A, Y, ridge=1e-9):
    n = A.shape[1]
    C = A.T @ A
    C = C + ridge * C.diagonal().mean() * torch.eye(n)
    return torch.cholesky_solve(A.T @ Y, torch.linalg.cholesky(C))


class Sequence:
    """lo, hi, mid: T x P arrays; mask: pixels that take part; w: weight of each map"""

    def __init__(s, lo, hi, mid, mask=None):
        s.lo, s.hi, s.mid = [torch.as_tensor(np.asarray(a, float).reshape(len(a), -1).T.copy()) for a in (lo, hi, mid)]
        s.T = s.lo.shape[1]
        d = (s.hi - s.lo)[(s.hi - s.lo) < INF / 2]
        s.q = float(d.median()) if len(d) else 0.1
        s.mask = None if mask is None else torch.as_tensor(np.asarray(mask).ravel().astype(bool))
        s.P = G * G if mask is None else int(s.mask.sum())
        s.w = torch.ones(s.T)
        s.margin = 0.0
        s.box = 1.5 if s.q < 0.01 else 1.0
        s.floor = (0.02 * s.q + 8e-4) ** 2
        Y = s.mid.T.reshape(s.T, G, G)
        s.rho = float(
            max(
                (
                    torch.cat([(Y[:, 1:] != Y[:, :-1]).flatten(), (Y[:, :, 1:] != Y[:, :, :-1]).flatten()])
                    .double()
                    .mean()
                ),
                0.02,
            )
        )
        s.corr = CORR / s.rho  # only pixels at a change of color carry information

    def sub(s, k):
        g = lambda a: a[:, torch.as_tensor(k)].T.numpy()
        n = Sequence(g(s.lo), g(s.hi), g(s.mid), None if s.mask is None else s.mask.numpy())
        n.q, n.floor, n.box, n.margin = s.q, s.floor, s.box, s.margin
        return n

    def project(s, M, rows=slice(None), fr=slice(None)):
        return torch.minimum(torch.maximum(M, s.lo[rows][:, fr]), s.hi[rows][:, fr])

    def coarse(s, Z, sc):  # smoothed sequence on every second pixel
        Y = blur(Z, torch.tensor(float(sc)))
        return Y.T.reshape(-1, G, G)[:, ::2, ::2].reshape(s.T, -1).T

    def mask2(s, sc):
        if s.mask is None:
            return None
        from scipy.ndimage import binary_erosion

        return torch.as_tensor(
            binary_erosion(s.mask.numpy().reshape(G, G), iterations=int(2 * sc), border_value=1)[::2, ::2]
            .ravel()
            .copy()
        )


class Model:
    def __init__(s, fam, k=0, asg=None):
        s.fam, s.k, s.asg = fam, k, asg  # asg: group of every map if the variogram was fitted anew from map to map

    def parts(s, th):
        return (
            [(th, slice(None))]
            if s.asg is None
            else [
                (th[m : m + 1], torch.as_tensor(np.where(s.asg == m)[0])) for m in range(len(th)) if (s.asg == m).any()
            ]
        )

    def A(s, S, th, sb, a, sc=0.0, half=False):
        W = weights(S, s.fam, th, s.k, pix=PX2 if half else PIX, aspect=None)
        v = torch.sqrt(torch.exp(2 * sb) + sc**2)
        return blur(W, v / 2, G // 2) if half else blur(W, v)


def clampth(fam, th):
    if len(th) == 0:
        return
    if fam.startswith("krige"):
        th.clamp_(np.log(4.0), np.log(600.0))
    elif fam == "lok":
        th[0].clamp_(np.log(4.0), np.log(600.0))
        th[1].clamp_(np.log(1e-5), np.log(1.5))
    elif fam in ("idw", "adw"):
        th.clamp_(np.log(0.6), np.log(8.0))
    else:
        th.clamp_(np.log(0.3), np.log(40.0))


def fit(
    seq, md, S, th, sb, a=0.0, its=30, lr=0.12, sc=0.0, Z=None, fixS=False, prior=None, box=None, lrt=0.06, half=None
):
    """prior = (sites the network proposed, precision of each); box = largest allowed move"""
    S = torch.tensor(np.asarray(S, float))
    th = torch.tensor(np.asarray(th, float))
    sb = torch.tensor(float(sb))
    a = torch.tensor(float(a))
    S0 = S.clone()
    half = sc > 0 if half is None else half
    P = [S, th, sb, a]
    [p.requires_grad_(True) for p in P]
    opt = torch.optim.Adam([dict(params=[S], lr=lr), dict(params=[th, sb, a], lr=lrt)], betas=(0.8, 0.95))
    kr = 2.0 if md.fam.startswith("krige") or md.fam == "lok" else 1.0
    best = (np.inf, None)
    Z = seq.mid if Z is None else Z
    if half:
        Yc = seq.coarse(Z, sc) if sc > 0 else None
        rows = seq.mask2(sc) if sc > 0 else (None if seq.mask is None else seq.mask.reshape(G, G)[::2, ::2].ravel())
        idx = torch.arange(G * G).reshape(G, G)[::2, ::2].ravel()
    else:
        rows = seq.mask
        idx = torch.arange(G * G)
    if rows is not None:
        idx = idx[rows]
    sw = seq.w**0.5
    for i in range(its):
        f = 0.5 + 0.5 * np.cos(np.pi * i / its)
        opt.param_groups[0]["lr"] = 0.0 if fixS else lr * (0.03 + 0.97 * f)
        opt.param_groups[1]["lr"] = lrt * kr * (0.05 + 0.95 * f)
        opt.zero_grad(set_to_none=True)
        try:
            if sc > 0:
                A = md.A(S, md.parts(th)[0][0], sb, a, sc, half)
                A = A if rows is None else A[rows]
                with torch.no_grad():
                    Y = Yc if rows is None else Yc[rows]
                    V = solveV(A, Y)
                l = (((Y - A @ V) * sw) ** 2).mean()
                obj = torch.log(l + seq.floor * 0.05)
                crit = float(obj.detach())
                v = float(l.detach())
            else:  # each pixel has its own noise level: a few badly explained pixels cannot steer the fit
                r2 = 0.0
                Y = torch.zeros(len(idx), seq.T)
                V = torch.zeros(len(S), seq.T)
                Zi = Z[idx]
                for tm, fr in md.parts(th):
                    A = md.A(S, tm, sb, a, sc, half)
                    A = A if rows is None else A[rows]
                    with torch.no_grad():
                        M = A @ solveV(A, Zi[:, fr])
                        Yf = seq.project(M, idx, fr)
                        q2 = (((Yf - M) * sw[fr]) ** 2).mean(1)
                        d = max(seq.floor, 0.3 * float(q2.mean()))
                        w = (d / (q2 + d)) ** 0.5
                        Vf = solveV(A * w[:, None], Yf * w[:, None])
                        Yf = seq.project(A @ Vf, idx, fr)
                        Y[:, fr] = Yf
                        V[:, fr] = Vf
                    r2 = r2 + (((Yf - A @ Vf) * sw[fr]) ** 2).sum(1)
                r2 = r2 / seq.T
                d2 = max(seq.floor, 0.3 * float(r2.detach().mean()))
                obj = torch.log(r2 + d2).mean()
                crit = float(torch.log(r2.detach() + seq.floor).mean())
                v = max(np.exp(crit) - seq.floor, 0.0)
        except (torch.linalg.LinAlgError, QhullError):
            break
        if not np.isfinite(v):
            break
        pr = 0.0
        if prior is not None and not fixS:
            pr = (prior[1] * ((S - prior[0]) ** 2).sum(1)).sum() * 2 * seq.corr / (seq.P * seq.T)
            obj = obj + pr
            pr = float(pr.detach())
        t = crit + pr
        if t < best[0]:
            best = (t, [p.detach().clone() for p in P], v, V, Y)
        if sc > 0 and v < 1e-14:
            break
        obj.backward()
        for p in P:
            if p.grad is not None:
                p.grad = torch.nan_to_num(p.grad)
        opt.step()
        with torch.no_grad():
            if box:
                S.copy_(torch.maximum(torch.minimum(S, S0 + box), S0 - box))
            if prior is not None and seq.box:
                b = torch.where(prior[1] > 0, seq.box, 1e3)[:, None]
                S.copy_(
                    torch.maximum(torch.minimum(S, prior[0] + b), prior[0] - b)
                )  # a marked site stays near its mark
            S.clamp_(-1.0 - seq.margin, G + seq.margin)
            sb.clamp_(np.log(0.12), np.log(SB["max"]))
            a.clamp_(-0.8, 0.8)
            clampth(md.fam, th)
    if best[1] is None:
        return np.inf, S0.numpy(), th.detach().numpy(), float(sb), float(a), Z, None
    if sc == 0 and not half:
        Zn = seq.mid.clone() if rows is not None else None
        Z = best[4] if rows is None else Zn.index_copy(0, idx, best[4])
    p = best[1]
    return best[2], p[0].numpy(), p[1].numpy(), float(p[2]), float(p[3]), Z, best[3]

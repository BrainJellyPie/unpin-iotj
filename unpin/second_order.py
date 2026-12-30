"""Second-order fit of sites, interpolator, and blur.
A color says only that the value lies in [lo, hi]. With a small rounding noise s the probability of a color is Phi((hi-m)/s) - Phi((lo-m)/s), and only pixels close to an edge of
their interval carry information. First-order steps crawl on this likelihood, because the latent values move along with the sites. Here sites, interpolator shape and blur take damped
scoring steps with the readings of every map eliminated by a Schur complement. The inverse curvature is the covariance of the sites.
"""

import numpy as np, torch
import model as F
from render import G, PIX, BLUR, _shift, _cov, weights

R2 = 2**0.5
f32 = torch.float32


def ncdf(x):
    return 0.5 * torch.erfc(-x / R2)


def npdf(x):
    return torch.exp(-0.5 * x * x) / (2 * np.pi) ** 0.5


def loglik(m, lo, hi, s, eps=0.004):
    """log likelihood, score and curvature (positive) of every pixel; eps: share of pixels whose color is simply wrong (compression, mixed colors)"""
    b, a = (hi - m) / s, (lo - m) / s
    p = torch.where(a > 0, ncdf(-a) - ncdf(-b), ncdf(b) - ncdf(a)).clamp(min=1e-300)
    fb, fa = npdf(b), npdf(a)
    g = (fa - fb) / p
    h = g**2 - (a.clamp(-1e8, 1e8) * fa - b.clamp(-1e8, 1e8) * fb) / p
    out = torch.where(m > hi, -b, torch.where(m < lo, a, torch.zeros_like(m)))
    tail = out > 5.0  # deep in the tail: the quadratic form
    lp = torch.where(tail, -0.5 * out**2 - torch.log(out.clamp(min=1.0)) - 0.919, torch.log(p))
    g = torch.where(tail, torch.where(m > hi, -out, out), g) / s
    h = torch.where(tail, torch.ones_like(h), h.clamp(min=0)) / s**2
    q = torch.sigmoid(lp - np.log(eps))
    return torch.logaddexp(lp, torch.full_like(lp, np.log(eps))), g * q, h * q


def bl32(X, sb):
    """blur of the columns of X [P, m] in single precision"""
    if sb < np.log(0.16):
        return X
    R = BLUR["R"]
    r = torch.arange(-R, R + 1, dtype=f32)
    w = torch.exp(-0.5 * (r / float(np.exp(sb))) ** 2)
    w = w / w.sum()
    K = torch.tensordot(w, _shift(G, R).to(f32), 1)
    m = X.shape[1]
    x = X.T.reshape(m, G, G)
    return ((K @ x) @ K.T).reshape(m, -1).T


def jac(fam, k, S, th, sb, V, idx):
    """derivative of the maps A(S) V with respect to every site: [2n, rows, maps]; closed form for smoothers and radial interpolants, finite differences otherwise"""
    n, T = len(S), V.shape[1]
    J = torch.empty(2 * n, len(idx), T, dtype=f32)
    sb = float(sb)
    if fam in ("idw", "nw"):
        W = weights(S, fam, th, k)
        M = (W @ V).to(f32)
        D = S[None] - PIX[:, None]
        D2 = (D**2).sum(-1)
        q = (
            -float(torch.exp(th[0])) / (D2 + 1e-6)
            if fam == "idw"
            else -float(torch.exp(-2 * th[0])) * torch.ones_like(D2)
        )
        C = (W * q)[..., None] * D
        C = C.to(f32)
        for i in range(n):
            for d in (0, 1):
                J[2 * i + d] = bl32(C[:, i, d : d + 1] * (V[i].to(f32)[None] - M), sb)[idx]
        return J
    if fam.startswith("krige") or fam in ("rbf_lin", "rbf_mq", "tps"):

        def phi(D2):  # radial function and its derivative divided by the distance
            d = torch.sqrt(D2 + 1e-12)
            if fam == "rbf_lin":
                return -d, -1 / d
            if fam == "rbf_mq":
                q = torch.sqrt(D2 + torch.exp(2 * th[0]))
                return -q, -1 / q
            if fam == "tps":
                l = torch.log(D2 + 1e-9)
                return 0.5 * D2 * l, l + 1.0
            r = torch.exp(th[0])
            f = _cov(fam, d, r)
            return f, (
                -3 / r * f / d
                if fam == "krige_exp"
                else (
                    -6 / r**2 * f
                    if fam == "krige_gau"
                    else torch.where(d < r, 1.5 * (-1 + (d / r) ** 2) / r / d, torch.zeros_like(d))
                )
            )

        DP = S[None] - PIX[:, None]
        DS = S[:, None] - S[None]
        B, dB = phi((DP**2).sum(-1))
        K, dK = phi((DS**2).sum(-1))
        nug = 1e-8 if fam in ("rbf_lin", "rbf_mq", "tps") else (1e-4 if fam == "krige_gau" else 1e-6) + 1e-6
        K = K + nug * torch.eye(n)
        dK = dK * (1 - torch.eye(n))
        Q, q = (
            (torch.cat([torch.ones(n, 1), S / G], 1), torch.cat([torch.ones(len(PIX), 1), PIX / G], 1))
            if fam == "tps"
            else (torch.ones(n, 1), torch.ones(len(PIX), 1))
        )
        m = Q.shape[1]
        KK = torch.cat([torch.cat([K, Q], 1), torch.cat([Q.T, torch.zeros(m, m)], 1)], 0)
        Ki = torch.linalg.inv(KK)
        al = Ki[:, :n] @ V
        Af = bl32((torch.cat([B, q], 1) @ Ki).to(f32), sb)[idx]
        dBb = bl32((dB[..., None] * DP).reshape(len(PIX), -1).to(f32), sb)[idx]  # [rows, 2n]
        for i in range(n):
            for d in (0, 1):
                c = dK[i] * DS[i, :, d]
                u = torch.zeros(n + m, T)
                u[:n] = c[:, None] * al[i]
                u[i] = c @ al[:n]
                if fam == "tps":
                    u[i] += al[n + 1 + d] / G
                    u[n + 1 + d] += al[i] / G
                J[2 * i + d] = dBb[:, 2 * i + d : 2 * i + d + 1] * al[i].to(f32)[None] - Af @ u.to(f32)
        return J
    z = torch.as_tensor(0.0)
    md = F.Model(fam, k)
    A = md.A(S, th, torch.as_tensor(sb), z)[idx]
    for i in range(n):
        for d in (0, 1):
            Q = S.clone()
            Q[i, d] += 1e-4
            J[2 * i + d] = (((md.A(Q, th, torch.as_tensor(sb), z)[idx] - A) / 1e-4) @ V).to(f32)
    return J


def polish(
    seq,
    md,
    S,
    th,
    sb,
    V=None,
    its=10,
    s_end=0.12,
    maxel=2.2e7,
    seed=0,
    step=1.2,
    verbose=False,
    prior=None,
    margin=3.0,
    smin=2e-4,
    corr=1.0,
    s0=None,
    eps=0.004,
):
    """prior: (sites, standard deviations) of the proposals or None. md.asg may give every group of maps its own shape parameter.
    Returns sites, th, sb, covariance [n, 2, 2], V, log likelihood per pixel, share of pixels outside their color"""
    S = torch.tensor(np.asarray(S, float))
    th = torch.tensor(np.asarray(th, float))
    sb = torch.tensor(float(np.clip(sb, np.log(0.12), np.log(F.SB["max"]))))
    n, T = len(S), seq.T
    z = torch.as_tensor(0.0)
    fam, k = md.fam, md.k
    parts = (
        [(slice(0, len(th)), torch.arange(T))]
        if md.asg is None
        else [(slice(m, m + 1), torch.as_tensor(np.where(md.asg == m)[0])) for m in range(len(th))]
    )
    Np = 2 * n + len(th) + 1
    rows = torch.arange(G * G) if seq.mask is None else torch.where(seq.mask)[0]
    Pmax = int(maxel / (Np * T))
    g = np.random.default_rng(seed)
    pick = lambda cap: (
        rows if cap >= len(rows) else rows[torch.as_tensor(np.sort(g.choice(len(rows), cap, replace=False)))]
    )

    def rend(S, th, sb):
        return [md.A(S, th[p], sb, z) for p, _ in parts]

    with torch.no_grad():
        idx = pick(min(Pmax, 4608))
        AA = rend(S, th, sb)
        if V is None:
            V = torch.zeros(n, T)
            for A, (_, fr) in zip(AA, parts):
                V[:, fr] = F.solveV(A[rows], seq.project(A[rows] @ F.solveV(A[rows], seq.mid[rows][:, fr]), rows, fr))
        else:
            V = V.clone()
        lo, hi = seq.lo[idx], seq.hi[idx]
        mul = lambda AA, V: (
            torch.stack([(A[idx] @ V[:, fr]) for A, (_, fr) in zip(AA, parts)], 0)[0]
            if len(parts) == 1
            else torch.zeros(len(idx), T).index_copy(
                1,
                torch.cat([fr for _, fr in parts]),
                torch.cat([A[idx] @ V[:, fr] for A, (_, fr) in zip(AA, parts)], 1),
            )
        )
        M = mul(AA, V)
        e = float((seq.project(M, idx) - M).pow(2).mean().sqrt())
        send = max(s_end * seq.q, smin)
        s = max(send, 2.0 * e, 0.3 * seq.q) if s0 is None else max(send, s0 * seq.q)
        lam = 1e-3
        C = None
        hist = []
        eye = torch.eye(n)

        def newV(AA, V, s, it_):  # readings for fixed sites
            V = V.clone()
            for _ in range(it_):
                _, gr, h = loglik(mul(AA, V), lo, hi, s, eps)
                for A, (_, fr) in zip(AA, parts):
                    a = A[idx]
                    H = torch.stack([(a * h[:, t : t + 1]).T @ a for t in fr.tolist()])
                    d = H.diagonal(dim1=1, dim2=2).mean(1)
                    H = H + (1e-6 * d + 1e-12)[:, None, None] * eye
                    V[:, fr] += torch.linalg.solve(H, (a.T @ gr[:, fr]).T[..., None])[..., 0].T
            return V

        def obj(M, S, s):
            v = float(loglik(M, lo, hi, s, eps)[0].sum()) / corr
            return v - (0.0 if prior is None else float((((S - prior[0]) / prior[1]) ** 2).sum()) / 2)

        for it in range(its):
            if it == its - 2 and len(idx) < min(len(rows), Pmax):
                idx = pick(Pmax)
                lo, hi = seq.lo[idx], seq.hi[idx]
            AA = rend(S, th, sb)
            V = newV(AA, V, s, 2)
            M = mul(AA, V)
            f0 = obj(M, S, s)
            h_ = 1e-4
            J = torch.zeros(Np, len(idx), T, dtype=f32)
            Asb = rend(S, th, sb + h_) if sb < np.log(F.SB["max"]) - 1e-3 else AA
            for (p, fr), A, A2 in zip(parts, AA, Asb):
                J[: 2 * n][:, :, fr] = jac(fam, k, S, th[p], sb, V[:, fr], idx)
                J[-1][:, fr] = (((A2 - A)[idx] / h_) @ V[:, fr]).to(f32)
                for j in range(p.start, p.stop):
                    q = th[p].clone()
                    q[j - p.start] += h_
                    J[2 * n + j][:, fr] = (((md.A(S, q, sb, z) - A)[idx] / h_) @ V[:, fr]).to(f32)
            J = torch.nan_to_num(J)
            _, gr, h = loglik(M, lo, hi, s, eps)
            Hs = torch.zeros(Np, Np)
            gs = torch.zeros(Np)
            for A, (_, fr) in zip(AA, parts):
                a = A[idx]
                a3 = a.to(f32)
                for t in fr.tolist():
                    Jt = J[:, :, t]
                    ht = h[:, t].to(f32)
                    Jh = Jt * ht
                    Hvv = (a * h[:, t : t + 1]).T @ a
                    Hvv = Hvv + (1e-7 * Hvv.diagonal().mean() + 1e-12) * eye
                    Hsv = (Jh @ a3).double()
                    gv = a.T @ gr[:, t]
                    X = torch.linalg.solve(Hvv, torch.cat([Hsv.T, gv[:, None]], 1))
                    Hs += (Jh @ Jt.T).double() - Hsv @ X[:, :-1]
                    gs += Jt.double() @ gr[:, t] - Hsv @ X[:, -1]
            Hs, gs = Hs / corr, gs / corr
            Hs = 0.5 * (Hs + Hs.T)
            Pd = torch.zeros(Np)
            if prior is not None:
                Pd[: 2 * n] = (1 / prior[1] ** 2).expand(n, 2).reshape(-1)
                gs[: 2 * n] -= ((S - prior[0]) / prior[1] ** 2).reshape(-1)
            Pd[2 * n :] += 1e-2
            ok = False
            f1 = -np.inf
            mv = 0.0
            for tr in range(6):
                D = torch.linalg.solve(Hs + torch.diag(Pd + lam * (Hs.diagonal() + 1e-9)), gs)
                dS = D[: 2 * n].reshape(n, 2)
                r = dS.norm(dim=1, keepdim=True)
                dS = dS * torch.clamp(step / (r + 1e-12), max=1.0)
                S1 = (S + dS).clamp(-margin, G - 1 + margin)
                th1 = th + D[2 * n : -1].clamp(-0.4, 0.4)
                sb1 = (sb + D[-1].clamp(-0.4, 0.4)).clamp(np.log(0.12), np.log(F.SB["max"]))
                if md.asg is None:
                    F.clampth(fam, th1)
                else:
                    th1.clamp_(np.log(4.0), np.log(600.0))
                try:
                    A1 = rend(S1, th1, sb1)
                    V1 = newV(A1, V, s, 2)
                    f1 = obj(mul(A1, V1), S1, s)
                except (torch.linalg.LinAlgError, F.QhullError):
                    f1 = -np.inf
                if np.isfinite(f1) and f1 > f0:
                    ok = True
                    mv = float((S1 - S).abs().max())
                    break
                lam = max(lam, 1e-3) * 10
            hist.append((s / seq.q, f0, f1, mv))
            C = Hs
            if verbose:
                print(
                    "   polish",
                    it,
                    "s/q %.3f" % (s / seq.q),
                    "f %.1f -> %.1f" % (f0, f1),
                    "max move %.4f" % mv,
                    "lam %.0e" % lam,
                )
            if ok:
                S, th, sb, V, lam = S1, th1, sb1, V1, max(lam / 10, 1e-6)
            if s > send * 1.001:
                s = max(send, s * 0.4)
                lam = min(lam, 1e-3)
            elif not ok or mv < 5e-4:
                break
        cov = torch.linalg.pinv(C + torch.diag(Pd + 1e-9), hermitian=True)[: 2 * n, : 2 * n].numpy()
        idx = rows
        lo, hi = seq.lo[idx], seq.hi[idx]
        M = mul(rend(S, th, sb), V)
        o = (seq.project(M, rows) - M).abs()
        L = loglik(M, lo, hi, send, eps)[0]
        return dict(
            S=S.numpy(),
            th=th.numpy(),
            sb=float(sb),
            cov=np.stack([cov[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] for i in range(n)]),
            V=V,
            hist=hist,
            viol=float((o > 0.02 * seq.q + 1e-9).double().mean()),
            ll=float(L.mean()),
            miss=(o / seq.q).pow(2).mean(1).sqrt().numpy(),
            rows=rows.numpy(),
            rq=float(o.pow(2).mean().sqrt()) / seq.q,
        )

"""First-order procedure of the ablation study, and functions that both procedures share:
proposals -> interpolator -> fit of the color intervals -> added and removed sites -> self-check."""

import numpy as np, torch, time
from render import *
import model as F
from scipy.ndimage import gaussian_filter, maximum_filter

FAMS = ["idw", "adw", "krige_exp", "krige_sph", "krige_gau", "lok", "rbf_lin", "rbf_mq", "tps", "tin", "nw"]
KS = dict(idw=(0, 4, 5, 6, 8, 10, 12, 15, 16, 20, 25), adw=(4, 5, 6, 8, 10, 12), lok=(8, 12, 16, 20))
K0 = dict(idw=0, adw=5, lok=12)
LAM = 3.0


def score(seq, l, S, lam=None, prior=None):
    n = len(S)
    return (
        pull(S, prior)[1] / seq.rho
        + 0.5 * seq.P * seq.T / F.CORR * np.log(l + seq.floor)
        + (LAM if lam is None else lam) * 0.5 * n * (seq.T + 2) * 2.0
    )


KAPPA = 12.0
BIRTH = 0.06


def pull(Sq, prior):
    """network proposals as a prior for the current sites: (targets, weights), and its cost including proposals that no site explains"""
    if prior is None or len(prior[0]) == 0:
        return None, 0.0
    S0, c, tau = prior
    D = np.linalg.norm(np.asarray(Sq)[:, None] - S0[None], axis=2)
    j = D.argmin(1)
    d = D[np.arange(len(Sq)), j]
    own = (d < 2.0) & (D.argmin(0)[j] == np.arange(len(Sq)))
    w = np.where(own, c[j] / (2 * tau**2), 0.0)
    lost = np.ones(len(S0), bool)
    lost[j[own]] = False
    return (torch.as_tensor(S0[j]), torch.as_tensor(w)), float((w * d**2).sum() + KAPPA * (c * lost).sum())


SB0 = dict(v=0.6)
th0 = lambda fam: np.log(np.array(FAMILY[fam][1], float))


def kscan(seq, fam, S, th, sb, Z, half, sc=0.0):
    R = []
    for k in KS[fam]:
        if k and k >= len(S):
            continue
        r = F.fit(seq, F.Model(fam, k), S, th, sb, 0.0, 5, Z=Z, fixS=True, sc=sc, half=half)
        R.append((r[0], k))
    return min(R)[1] if R else K0[fam]


def refine(
    seq,
    S0,
    conf=None,
    fams=None,
    cand=None,
    budget=1.0,
    lam=None,
    verbose=False,
    known=None,
    rounds=6,
    wide=10.0,
    tau=0.6,
    top=2,
    start=None,
):
    """S0: proposals; conf: their heat; fams: {family: posterior probability}"""
    t0 = time.time()
    S0 = np.asarray(S0, float)
    it = lambda a: max(6, int(a * budget))
    n0 = len(S0)
    if n0 < 3:
        return None
    conf = np.ones(n0) if conf is None else np.asarray(conf)
    fams = {f: 1.0 for f in FAMS} if fams is None else fams
    C = []
    pr = (torch.as_tensor(S0), torch.as_tensor(conf / (2 * tau**2)))
    prn = (S0, conf, tau) if start is None else None
    kf = [f for f in fams if f.startswith("krige")]
    r0 = None
    if kf and sum(fams[f] for f in kf) > 0.3 and seq.T >= 6 and start is None:
        seq, r0 = same_range(seq, max(kf, key=lambda f: fams[f]), S0)

    def lost(S):
        D = np.linalg.norm(S0[:, None] - S[None], axis=2).min(1)
        return float((conf * (D > 1.6)).sum() / conf.sum())

    for fam in sorted(
        fams, key=lambda f: -fams[f]
    ):  # 1. coarse fits: every plausible family, and a few neighbor counts
        for k in ([known[1]] if known is not None else dict(idw=(0, 12, 6), adw=(5, 8), lok=(12,)).get(fam, (0,))):
            if k and k >= n0 and fam != "adw":
                continue
            th, sb, S = (
                (np.array([r0]) if r0 is not None and fam.startswith("krige") else th0(fam)),
                np.log(SB0["v"]),
                S0,
            )
            md = F.Model(fam, k)
            if start is not None and fam in start:
                th = start[fam]
            elif fam == "nw" or (fam in ("krige_gau", "tps") and conf.mean() < 0.3):
                l, S, th, sb, a, _, _ = F.fit(seq, md, S, th, sb, 0.0, it(20), lr=0.3, sc=2.5, box=wide)
                l, S, th, sb, a, _, _ = F.fit(
                    seq, md, S, th, sb, 0.0, it(16), sc=1.0
                )  # smooth maps are searched from coarse to fine
            l, S, th, sb, a, _, _ = F.fit(
                seq, md, S, th, np.log(0.3) if fam == "tin" else sb, 0.0, it(20), lr=0.08, half=True, prior=pr
            )
            C.append([l, fam, k, S, th, sb])
            if verbose:
                print(
                    "     ",
                    fam,
                    k,
                    "coarse",
                    round(np.sqrt(l), 5),
                    "lost",
                    round(lost(S), 2),
                    "pi",
                    round(fams[fam], 2),
                )
    N = seq.P * seq.T / F.CORR
    C.sort(key=lambda r: np.log(r[0] + seq.floor) + 1.0 * lost(r[3]) - 0.5 * np.log(fams[r[1]] + 0.02))
    B = []
    crit = lambda r: np.log(r[0] + seq.floor) + 1.0 * lost(r[3]) - 0.5 * np.log(fams[r[1]] + 0.02)
    for l, fam, k, S, th, sb in [
        c for c in C[:top] if crit(c) < crit(C[0]) + 0.6
    ]:  # 2. the best two are carried to full resolution, with birth and death
        l, S, th, sb, a, Z, V = F.fit(seq, F.Model(fam, k), S, th, sb, 0.0, it(24), prior=pr)
        md = F.Model(fam, k)
        md, l, S, th, sb, Z, V = rescan(seq, md, l, S, th, sb, Z, V, known, it(14))
        st = (l, S, th, sb, Z, V)
        best = score(seq, l, S, lam, prn)
        if verbose:
            print(
                "   ",
                fam,
                md.k,
                np.exp(th).round(2),
                "blur",
                round(np.exp(sb), 2),
                "rms/q %.3f" % (np.sqrt(l) / seq.q),
                round(time.time() - t0, 1),
            )
        st, best, md = moves(seq, md, st, best, cand, lam, 2 if len(C) > 1 else rounds, it, verbose, t0, known, prn)
        B.append((best, md, st))
    B.sort(key=lambda r: r[0] + 2.0 * N * 0)
    best, md, st = B[0]
    if len(C) > 1:
        st, best, md = moves(seq, md, st, best, cand, lam, rounds, it, verbose, t0, known, prn)
    l, S, th, sb, a, Z, V = F.fit(seq, md, *st[1:4], 0.0, it(50), lr=0.05, Z=st[4], prior=pull(st[1], prn)[0])
    D = np.linalg.norm(S0[:, None] - S[None], axis=2)
    return dict(
        S=S,
        fam=md.fam,
        k=md.k,
        maps=seq.T,
        th=np.exp(th),
        blur=float(np.exp(sb)),
        rms=float(np.sqrt(l)),
        rq=float(np.sqrt(l) / seq.q),
        kept=1 - lost(S),
        new=float((D.min(0) > 1.6).mean()),
        pf=float(fams[md.fam]),
        n0=n0,
        score=float(best),
        sec=time.time() - t0,
        coarse=[(c[1], c[2], float(c[0])) for c in C],
        V=V,
        sb=sb,
        lth=th,
        Z=Z,
    )


def rescan(seq, md, l, S, th, sb, Z, V, known, its):
    """one-dimensional scans over what has no useful gradient: the neighbor count, and the blur when it starts on the wrong side"""
    if md.fam in KS and known is None:
        k2 = kscan(seq, md.fam, S, th, sb, Z, True)
        if k2 != md.k:
            r = F.fit(seq, F.Model(md.fam, k2), S, th, sb, 0.0, its, Z=Z)
            if r[0] < l:
                md = F.Model(md.fam, k2)
                l, S, th, sb, _, Z, V = r
    R = [
        (F.fit(seq, md, S, th, np.log(b), 0.0, 3, Z=seq.mid, fixS=True, lrt=1e-6)[0], np.log(b))
        for b in ((0.13, 0.35, 0.6, 0.9, 1.25) if F.SB["max"] < 2 else (0.7 * SB0["v"], SB0["v"], 1.3 * SB0["v"]))
        if abs(np.log(b) - sb) > 0.3
    ]
    if R and min(R)[0] < l * 1.5:
        r = F.fit(seq, md, S, th, min(R)[1], 0.0, its, Z=seq.mid)
        if r[0] < l:
            l, S, th, sb, _, Z, V = r
    return md, l, S, th, sb, Z, V


def same_range(seq, fam, S, tol=0.3):
    """kriging software may refit the variogram to every map. Each map is matched to its best range with the proposals held in place, and the largest group of maps that share a range is kept."""
    R = np.log(np.geomspace(4.0, 300.0, 14))
    L = []
    idx = torch.arange(G * G).reshape(G, G)[::2, ::2].ravel()
    idx = idx if seq.mask is None else idx[seq.mask[idx]]
    row = slice(None) if seq.mask is None else seq.mask.reshape(G, G)[::2, ::2].ravel()
    md = F.Model(fam)
    with torch.no_grad():
        for r in R:
            A = md.A(
                torch.as_tensor(S), torch.tensor([r]), torch.log(torch.tensor(0.5)), torch.as_tensor(0.0), 0.0, True
            )[row]
            Q = A @ F.solveV(A, seq.mid[idx])
            for _ in range(2):
                Q = A @ F.solveV(A, seq.project(Q, idx))
            L.append(torch.log((seq.project(Q, idx) - Q) ** 2 + seq.floor).mean(0).numpy())
    L = np.array(L)
    b = R[L.argmin(0)]
    info = seq.mid[idx].std(0).numpy()
    info = np.minimum(info / (np.median(info) + 1e-9), 1.0)
    n = [(info * (np.abs(b - r) <= tol)).sum() for r in R]
    r = R[int(np.argmax(n))]
    k = np.where((np.abs(b - r) <= tol) & (info > 0.1))[0]
    return (seq, None) if len(k) < 4 or len(k) > 0.85 * seq.T else (seq.sub(k), float(r))


def moves(seq, md, st, best, cand, lam, rounds, it, verbose, t0, known, prn=None):
    """greedy birth and death; every move is kept only if the description gets shorter"""
    fail = 0
    for r in range(rounds):
        ok = False
        l, S, th, sb, Z, V = st
        S1 = (
            birth(seq, md, S, th, sb, Z, V, cand, l) if l > (BIRTH * seq.q) ** 2 else S
        )  # a sequence that is explained within its colors needs no further site
        if len(S1) > len(S):
            q = F.fit(seq, md, S1, th, sb, 0.0, it(20), lr=0.15, Z=Z, prior=pull(S1, prn)[0])
            s = score(seq, q[0], q[1], lam, prn)
            if s < best - 1.0 and np.log(l + seq.floor) - np.log(q[0] + seq.floor) > 1.5 * (len(S1) - len(S)) / len(S1):
                st, best, ok = (q[0], q[1], q[2], q[3], q[5], q[6]), s, True
        for _ in range(3):
            l, S, th, sb, Z, V = st
            w = weakest(seq, md, S, th, sb, Z)
            if w is None:
                break
            q = F.fit(seq, md, w, th, sb, 0.0, it(18), lr=0.12, Z=Z, prior=pull(w, prn)[0])
            s = score(seq, q[0], q[1], lam, prn)
            if s < best:
                st, best, ok = (q[0], q[1], q[2], q[3], q[5], q[6]), s, True
            else:
                break
        if verbose:
            print(
                "      move",
                r,
                "n",
                len(st[1]),
                "score",
                round(best, 1),
                "rms/q %.3f" % (np.sqrt(st[0]) / seq.q),
                round(time.time() - t0, 1),
            )
        if ok and r % 2 == 0:
            md, *st = rescan(seq, md, *st, known, it(12))
            st = tuple(st)
            best = min(best, score(seq, st[0], st[1], lam, prn))
        if not ok:
            fail += 1
            if fail == 2 or st[0] < (0.15 * seq.q) ** 2:
                break
            q = F.fit(
                seq, md, st[1], st[2], st[3], 0.0, it(24), lr=0.08, Z=st[4], prior=pull(st[1], prn)[0]
            )  # converge further, then try once more
            if q[0] < st[0]:
                st = (q[0], q[1], q[2], q[3], q[5], q[6])
                best = score(seq, q[0], q[1], lam, prn)
    return st, best, md


def half_loss(seq, md, th, sb, Z):
    idx = torch.arange(G * G).reshape(G, G)[::2, ::2].ravel()
    row = slice(None)
    if seq.mask is not None:
        row = seq.mask[idx]
        idx = idx[row]
    sw = seq.w**0.5
    tth, tsb, z = torch.as_tensor(th), torch.as_tensor(sb), torch.as_tensor(0.0)
    Zi = Z[idx]

    def loss(S):
        try:
            with torch.no_grad():
                r2 = 0.0
                for tm, fr in md.parts(tth):
                    A = md.A(torch.as_tensor(S), tm, tsb, z, 0.0, True)[row]
                    Q = A @ F.solveV(A, Zi[:, fr])
                    Q = A @ F.solveV(A, seq.project(Q, idx, fr))
                    r2 = r2 + (((seq.project(Q, idx, fr) - Q) * sw[fr]) ** 2).sum(1)
                return max(float(torch.exp(torch.log(r2 / seq.T + seq.floor).mean())) - seq.floor, 0.0)
        except (torch.linalg.LinAlgError, F.QhullError):
            return np.inf

    return loss


def birth(seq, md, S, th, sb, Z, V, cand, l, mx=10):
    with torch.no_grad():
        M = torch.zeros(G * G, seq.T)
        for tm, fr in md.parts(torch.as_tensor(th)):
            M[:, fr] = md.A(torch.as_tensor(S), tm, torch.as_tensor(sb), torch.as_tensor(0.0)) @ V[:, fr]
        R = (seq.project(M) - M) * seq.w**0.5
        if seq.mask is not None:
            R = R * seq.mask[:, None]
    E = (R**2).mean(1).numpy().reshape(G, G)
    C = []
    for s in (1.0, 2.5):
        H = gaussian_filter(E, s)
        pk = maximum_filter(H, 7) == H
        y, x = np.where(pk)
        o = np.argsort(-H[y, x])[: mx // 2]
        C += [np.array([x[i], y[i]], float) for i in o if H[y[i], x[i]] > 2 * H.mean()]
    C += [np.asarray(c, float) for c in (cand[:mx] if cand is not None else [])]
    C = [
        c
        for i, c in enumerate(C)
        if np.min(np.linalg.norm(S - c, axis=1)) > 1.6 and all(np.linalg.norm(c - d) > 1.5 for d in C[:i])
    ]
    if not C:
        return S
    L = half_loss(seq, md, th, sb, Z)
    b = L(S)
    g = np.array([np.log(b + seq.floor) - np.log(L(np.vstack([S, c])) + seq.floor) for c in C])
    o = np.argsort(-g)
    need = 2 * F.CORR * LAM * (seq.T + 2) / (seq.P * seq.T)
    add = []
    weak = np.array(cand) if cand is not None and len(cand) else np.zeros((0, 2))
    for i in o[:3]:
        marked = (
            len(weak) and np.min(np.linalg.norm(weak - C[i], axis=1)) < 1.6
        )  # a place where the network saw nothing at all needs far more evidence
        if (
            g[i] > (need if marked else max(need, 4.0 / len(S)))
            and g[i] > 0.5 * g[o[0]]
            and all(np.linalg.norm(C[i] - c) > 8 for c in add)
        ):
            add.append(C[i])
    return np.vstack([S] + [np.array(add)]) if add else S


def weakest(seq, md, S, th, sb, Z):
    """the sites whose removal hurts least; two sites closer than 1.8 pixels are first merged"""
    n = len(S)
    if n <= 4:
        return None
    D = np.linalg.norm(S[:, None] - S[None], axis=2) + 99 * np.eye(n)
    i, j = np.unravel_index(D.argmin(), D.shape)
    if D[i, j] < 1.8:
        return np.vstack([np.delete(S, [i, j], 0), S[[i, j]].mean(0)])
    L = half_loss(seq, md, th, sb, Z)
    b = np.log(L(S) + seq.floor)
    g = np.array([np.log(L(np.delete(S, i, 0)) + seq.floor) - b for i in range(n)])
    o = np.argsort(g)
    need = 2 * F.CORR * LAM * (seq.T + 2) / (seq.P * seq.T)
    m = max(1, int((g < need).sum()))
    m = min(m, max(1, n // 6))
    return None if g[o[0]] > 1.2 else np.delete(S, o[:m], 0)  # losing any site would ruin the fit: nothing to test


def gate(r, seq, c):
    """self-check: the redrawn maps must match the published one, and must not have given up what the network saw clearly"""
    if r is None or not np.isfinite(r["rq"]):
        return False
    if r.get("smooth"):
        return r["rq"] < GATE["smooth"]
    return r["rq"] < GATE["rq"] and (r["kept"] > GATE["kept"] or len(c) < 5)


GATE = dict(rq=0.5, kept=0.75, smooth=1.0)


def fuse(r, seq, P0):
    """how far the redrawn position is trusted over the learned one: fully where fine colors are matched closely, by half otherwise"""
    S = r["S"].copy()
    w = 0.0 if seq.q < 0.01 and r["rq"] < 0.1 else 0.5
    if w == 0 or len(P0) == 0 or r.get("smooth"):
        return S
    D = np.linalg.norm(S[:, None] - P0[None], axis=2)
    j = D.argmin(1)
    for i in range(len(S)):
        if D[i, j[i]] < 1.5 and D[:, j[i]].argmin() == i:
            S[i] = (1 - w) * S[i] + w * P0[j[i]]
    return S


THR = 0.24


def unpin(X, lo, hi, seed=0, blur0=None, **kw):
    """blur0: strength of a blur that the publisher is known to have added"""
    if blur0:
        BLUR["R"], F.SB["max"], SB0["v"] = int(np.ceil(3 * 1.4 * max(blur0, 1.2))), max(1.7, 1.4 * blur0), blur0
    try:
        return _unpin(X, lo, hi, seed, **kw)
    finally:
        BLUR["R"], F.SB["max"], SB0["v"] = 5, 1.7, 0.6


def _unpin(
    X, lo, hi, seed=0, mask=None, passes=8, thr=None, known=None, fams=None, verbose=False, budget=1.0, net=None, tag=""
):
    """the attack on one sequence"""
    import propose

    t0 = time.time()
    h, off, pf = propose.heat("UNPIN", X, seed, tag, passes) if net is None else net
    thr = THR if thr is None else thr
    P0, c = propose.peaks(h, off, thr)
    Pl, cl = propose.peaks(h, off, 0.04)
    if mask is not None:
        m = np.asarray(mask).reshape(G, G).astype(bool)
        ok = lambda P: (
            m[np.clip(P[:, 1].round().astype(int), 0, G - 1), np.clip(P[:, 0].round().astype(int), 0, G - 1)]
            if len(P)
            else np.zeros(0, bool)
        )
        P0, c = P0[ok(P0)], c[ok(P0)]
        Pl, cl = Pl[ok(Pl)], cl[ok(Pl)]
    fm = (
        {FAMS[j]: float(pf[j]) for j in np.argsort(-pf)[:4] if pf[j] > 0.05 or j == pf.argmax()}
        if fams is None
        else fams
    )
    S0, c0 = P0, np.clip(c, 0.2, 1.0)
    if len(S0) < 6:
        S0, c0 = Pl[:20], np.clip(cl[:20], 0.05, 1.0)  # smooth maps leave few marks: start from the weak ones
    start = None
    if (
        pf[FAMS.index("nw")] > 0.25 and len(X) >= 6 and fams is None
    ):  # a kernel smoother leaves no marks at the sites, but it can be inverted in closed form
        import smoother

        try:
            q = smoother.start_at_rank(np.asarray(X, float), float(np.median((hi - lo)[(hi - lo) < F.INF / 2])))
        except Exception:
            q = None
        if q is not None and q["res"] < 0.35 and 1.0 < q["bw"] < 20.0:
            s = q["S"][((q["S"] > -4) & (q["S"] < G + 3)).all(1)]
            if len(s) >= 3:
                start = dict(nw=np.log([np.clip(q["bw"], 1.0, 20.0)]))
                rn = refine(
                    F.Sequence(lo, hi, X, mask),
                    np.clip(s, 0, G - 1),
                    np.full(len(s), 0.3),
                    dict(nw=1.0),
                    budget=budget,
                    start=start,
                )
    cand = [p for p in Pl if len(S0) == 0 or np.linalg.norm(S0 - p, axis=1).min() > 1.6]
    seq = F.Sequence(lo, hi, X, mask)
    r = refine(seq, S0, c0, fm, cand, budget=budget, known=known, verbose=verbose) if len(S0) >= 3 else None
    if start is not None and rn is not None and (r is None or rn["score"] < r["score"]):
        rn["kept"] = 1.0
        r = rn
        r["smooth"] = True
    if r is None:
        r = dict(
            S=P0,
            fam=FAMS[int(pf.argmax())],
            k=0,
            th=np.zeros(0),
            blur=0.0,
            rq=np.inf,
            kept=0.0,
            new=0.0,
            pf=0.0,
            n0=len(P0),
            Z=None,
            V=None,
        )
    r["ok"] = gate(r, seq, c)
    r["final"] = fuse(r, seq, P0) if r["ok"] else P0
    if (
        r["ok"] and not r.get("smooth") and len(P0) >= 5 and np.mean(c) > 0.5
    ):  # clear marks everywhere: a crowd of unmarked extra sites means that the model is slightly wrong
        D = np.linalg.norm(r["final"][:, None] - P0[None], axis=2).min(1)
        if (D > 1.6).sum() > 0.2 * len(P0):
            r["final"] = r["final"][D <= 1.6]
    r.update(P0=P0, c0=c, heat=h, pi=pf, q=seq.q, T=len(X), sec=time.time() - t0)
    return r
